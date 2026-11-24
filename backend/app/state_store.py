"""Student state store supporting in-memory storage and Upstash Redis.

Key formats:
- Mastery & Profile: `student:{student_id}:mastery`
- GlassKT Engine History: `student:{student_id}:history` (JSON list of last 50 verified interactions)

Cold start: mastery_vector = [0.50] * 15, total_xp = 0, error_streak = 0, history = []
"""
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Optional

import httpx

from shared.concepts import CONCEPT_NAMES
from shared.constants import (
    COLD_START_ERROR_STREAK,
    COLD_START_MASTERY,
    COLD_START_XP,
    NUM_CONCEPTS,
    AffectState,
    RLAction,
    mastery_key,
)
from shared.schemas import HistoryEntry, StudentProfile

log = logging.getLogger("shikshatrace.state")
MAX_HISTORY = 200


def create_cold_start_profile(student_id: str) -> StudentProfile:
    """Create default cold-start profile for a new student ID."""
    return StudentProfile(
        student_id=student_id,
        total_xp=COLD_START_XP,
        error_streak=COLD_START_ERROR_STREAK,
        mastery_vector=[COLD_START_MASTERY] * NUM_CONCEPTS,
        history=[],
    )


def apply_student_update(
    profile: StudentProfile,
    new_mastery: list[float] | None = None,
    xp_awarded: int = 0,
    is_step_correct: int = -1,
    history_entry: HistoryEntry | dict[str, Any] | None = None,
    current_level: int | None = None,
    bottleneck_concept_id: int | None = None,
    bottleneck_concept_name: str | None = None,
    affect_state: AffectState | str | None = None,
) -> StudentProfile:
    """Apply contract-compliant mastery, XP, streak, and history updates to a StudentProfile."""
    if is_step_correct == 1:
        profile.error_streak = 0
        if new_mastery is not None:
            profile.mastery_vector = new_mastery
    elif is_step_correct == 0:
        profile.error_streak += 1
        if new_mastery is not None:
            profile.mastery_vector = new_mastery

    profile.total_xp += xp_awarded
    if current_level is not None:
        profile.current_level = current_level
    if bottleneck_concept_id is not None:
        profile.bottleneck_concept_id = bottleneck_concept_id
    if bottleneck_concept_name is not None:
        profile.bottleneck_concept_name = bottleneck_concept_name
    if affect_state is not None:
        profile.affect_state = (
            affect_state if isinstance(affect_state, AffectState) else AffectState(affect_state)
        )
    if history_entry is not None:
        entry = (
            history_entry
            if isinstance(history_entry, HistoryEntry)
            else HistoryEntry.model_validate(history_entry)
        )
        profile.history.append(entry)
    profile.history = profile.history[-MAX_HISTORY:]
    return profile


class BaseStateStore:
    """Base interface defining state store methods."""

    def get_student_state(self, student_id: str) -> StudentProfile:
        raise NotImplementedError

    def update_student_state(
        self,
        student_id_or_profile: str | StudentProfile,
        new_mastery: list[float] | None = None,
        xp_awarded: int = 0,
        is_step_correct: int = -1,
        history_entry: HistoryEntry | dict[str, Any] | None = None,
        current_level: int | None = None,
        bottleneck_concept_id: int | None = None,
        bottleneck_concept_name: str | None = None,
        affect_state: AffectState | str | None = None,
    ) -> StudentProfile:
        raise NotImplementedError

    def reset_student_state(self, student_id: str) -> StudentProfile:
        raise NotImplementedError

    def get_engine_history(self, student_id: str) -> list[dict[str, Any]]:
        """Get recent verified interaction history for the GlassKT engine (last 50)."""
        raise NotImplementedError

    def set_engine_history(self, student_id: str, history: list[dict[str, Any]]) -> None:
        """Save recent verified interaction history for the GlassKT engine."""
        raise NotImplementedError

    def upsert_student_identity(
        self,
        student_id: str,
        email: str = "",
        display_name: str = "",
        avatar_url: str = "",
        auth_provider: str = "google",
    ) -> None:
        """Optional hook to persist OAuth identity metadata (email, name, avatar)."""
        return None

    # Aliases for backward compatibility
    def load(self, student_id: str) -> StudentProfile:
        return self.get_student_state(student_id)

    def save(self, profile: StudentProfile) -> None:
        self.update_student_state(profile)

    def reset(self, student_id: str) -> StudentProfile:
        return self.reset_student_state(student_id)


class InMemoryStateStore(BaseStateStore):
    """In-memory dictionary state store."""

    def __init__(self):
        self._data: dict[str, str] = {}
        self._engine_history: dict[str, list[dict[str, Any]]] = {}

    def get_student_state(self, student_id: str) -> StudentProfile:
        raw = self._data.get(student_id)
        if raw is None:
            return create_cold_start_profile(student_id)
        return StudentProfile.model_validate_json(raw)

    def update_student_state(
        self,
        student_id_or_profile: str | StudentProfile,
        new_mastery: list[float] | None = None,
        xp_awarded: int = 0,
        is_step_correct: int = -1,
        history_entry: HistoryEntry | dict[str, Any] | None = None,
        current_level: int | None = None,
        bottleneck_concept_id: int | None = None,
        bottleneck_concept_name: str | None = None,
        affect_state: AffectState | str | None = None,
    ) -> StudentProfile:
        if isinstance(student_id_or_profile, StudentProfile):
            profile = student_id_or_profile
        else:
            profile = self.get_student_state(student_id_or_profile)
            # Contract Rules:
            # If is_step_correct == 1: reset error_streak = 0
            # If is_step_correct == 0: increment error_streak += 1
            # If is_step_correct == -1: DO NOT update mastery_vector or error_streak
            if is_step_correct == 1:
                profile.error_streak = 0
                if new_mastery is not None:
                    profile.mastery_vector = new_mastery
            elif is_step_correct == 0:
                profile.error_streak += 1
                if new_mastery is not None:
                    profile.mastery_vector = new_mastery
            elif is_step_correct == -1:
                pass  # unverifiable step, neither mastery nor streak is updated

            profile.total_xp += xp_awarded
            if current_level is not None:
                profile.current_level = current_level
            if bottleneck_concept_id is not None:
                profile.bottleneck_concept_id = bottleneck_concept_id
            if bottleneck_concept_name is not None:
                profile.bottleneck_concept_name = bottleneck_concept_name
            if affect_state is not None:
                profile.affect_state = (
                    affect_state if isinstance(affect_state, AffectState) else AffectState(affect_state)
                )
            if history_entry is not None:
                entry = (
                    history_entry
                    if isinstance(history_entry, HistoryEntry)
                    else HistoryEntry.model_validate(history_entry)
                )
                profile.history.append(entry)

        profile.history = profile.history[-MAX_HISTORY:]
        self._data[profile.student_id] = profile.model_dump_json()
        return profile

    def reset_student_state(self, student_id: str) -> StudentProfile:
        self._data.pop(student_id, None)
        self._engine_history.pop(student_id, None)
        return create_cold_start_profile(student_id)

    def get_engine_history(self, student_id: str) -> list[dict[str, Any]]:
        return list(self._engine_history.get(student_id, []))

    def set_engine_history(self, student_id: str, history: list[dict[str, Any]]) -> None:
        self._engine_history[student_id] = [dict(h) for h in history]


class RedisStateStore(BaseStateStore):
    """Upstash Redis state store using redis / redis.asyncio.

    Keys:
    - `student:{student_id}:mastery`: student profile & mastery vector
    - `student:{student_id}:history`: GlassKT interaction history JSON list
    """

    def __init__(self, redis_url: str):
        import redis

        self._r = redis.Redis.from_url(redis_url, decode_responses=True)
        # Test connection synchronously on initialization
        self._r.ping()

    @staticmethod
    def _key(student_id: str) -> str:
        return mastery_key(student_id)

    @staticmethod
    def _meta_key(student_id: str) -> str:
        return f"student:{student_id}:meta"

    @staticmethod
    def _history_key(student_id: str) -> str:
        return f"student:{student_id}:history"

    def get_student_state(self, student_id: str) -> StudentProfile:
        try:
            raw = self._r.get(self._key(student_id))
            if raw is None:
                return create_cold_start_profile(student_id)
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return StudentProfile.model_validate(parsed)
            # If stored as raw list of floats
            meta_raw = self._r.get(self._meta_key(student_id))
            meta = json.loads(meta_raw) if meta_raw else {}
            return StudentProfile(student_id=student_id, mastery_vector=parsed, **meta)
        except Exception as exc:
            log.warning("Redis get_student_state failed (%s); returning cold start profile", exc)
            return create_cold_start_profile(student_id)

    def update_student_state(
        self,
        student_id_or_profile: str | StudentProfile,
        new_mastery: list[float] | None = None,
        xp_awarded: int = 0,
        is_step_correct: int = -1,
        history_entry: HistoryEntry | dict[str, Any] | None = None,
        current_level: int | None = None,
        bottleneck_concept_id: int | None = None,
        bottleneck_concept_name: str | None = None,
        affect_state: AffectState | str | None = None,
    ) -> StudentProfile:
        if isinstance(student_id_or_profile, StudentProfile):
            profile = student_id_or_profile
        else:
            profile = self.get_student_state(student_id_or_profile)
            if is_step_correct == 1:
                profile.error_streak = 0
                if new_mastery is not None:
                    profile.mastery_vector = new_mastery
            elif is_step_correct == 0:
                profile.error_streak += 1
                if new_mastery is not None:
                    profile.mastery_vector = new_mastery
            elif is_step_correct == -1:
                pass

            profile.total_xp += xp_awarded
            if current_level is not None:
                profile.current_level = current_level
            if bottleneck_concept_id is not None:
                profile.bottleneck_concept_id = bottleneck_concept_id
            if bottleneck_concept_name is not None:
                profile.bottleneck_concept_name = bottleneck_concept_name
            if affect_state is not None:
                profile.affect_state = (
                    affect_state if isinstance(affect_state, AffectState) else AffectState(affect_state)
                )
            if history_entry is not None:
                entry = (
                    history_entry
                    if isinstance(history_entry, HistoryEntry)
                    else HistoryEntry.model_validate(history_entry)
                )
                profile.history.append(entry)

        profile.history = profile.history[-MAX_HISTORY:]
        try:
            self._r.set(self._key(profile.student_id), profile.model_dump_json())
        except Exception as exc:
            log.warning("Redis update_student_state write failed (%s)", exc)
        return profile

    def reset_student_state(self, student_id: str) -> StudentProfile:
        try:
            self._r.delete(self._key(student_id), self._meta_key(student_id), self._history_key(student_id))
        except Exception as exc:
            log.warning("Redis reset_student_state failed (%s)", exc)
        return create_cold_start_profile(student_id)

    def get_engine_history(self, student_id: str) -> list[dict[str, Any]]:
        try:
            raw = self._r.get(self._history_key(student_id))
            if raw is None:
                return []
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, list) else []
        except Exception as exc:
            log.warning("Redis get_engine_history failed (%s); returning empty history", exc)
            return []

    def set_engine_history(self, student_id: str, history: list[dict[str, Any]]) -> None:
        try:
            self._r.set(self._history_key(student_id), json.dumps(history))
        except Exception as exc:
            log.warning("Redis set_engine_history failed (%s)", exc)


class SupabaseStateStore(BaseStateStore):
    """Normalized PostgreSQL state store backed by Supabase PostgREST API.

    Tables:
    - public.students             (OAuth identity + live session KPIs)
    - public.student_mastery      (15 normalized rows per student)
    - public.interaction_turns    (normalized turn diagnostics; no raw images)
    - public.glasskt_trajectories (sequential verified steps for GlassKT)
    """

    def __init__(self, supabase_url: str, supabase_key: str):
        cleaned = supabase_url.strip().rstrip("/")
        if cleaned.endswith("/rest/v1"):
            cleaned = cleaned[: -len("/rest/v1")]
        self.base_url = cleaned
        self.rest_base = f"{self.base_url}/rest/v1"
        self.headers = {
            "apikey": supabase_key,
            "Authorization": f"Bearer {supabase_key}",
            "Content-Type": "application/json",
        }
        # Reuse a single keep-alive HTTP client so we don't repeat TLS handshakes every query
        self._client = httpx.Client(
            headers=self.headers,
            timeout=10.0,
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=6),
        )
        self._known_students: set[str] = set()
        self._synced_identities: set[str] = set()
        # Verify normalized schema reachability once on startup
        resp = self._client.get(f"{self.rest_base}/students?select=student_id&limit=1")
        resp.raise_for_status()

    def _table_url(self, table: str) -> str:
        return f"{self.rest_base}/{table}"

    def _upsert(self, table: str, payload: dict[str, Any] | list[dict[str, Any]], on_conflict: str) -> None:
        resp = self._client.post(
            self._table_url(table),
            headers={"Prefer": "resolution=merge-duplicates,return=minimal"},
            params={"on_conflict": on_conflict},
            json=payload,
        )
        resp.raise_for_status()

    def _insert(self, table: str, payload: dict[str, Any] | list[dict[str, Any]]) -> None:
        resp = self._client.post(
            self._table_url(table),
            headers={"Prefer": "return=minimal"},
            json=payload,
        )
        resp.raise_for_status()

    def upsert_student_identity(
        self,
        student_id: str,
        email: str = "",
        display_name: str = "",
        avatar_url: str = "",
        auth_provider: str = "google",
    ) -> None:
        if not (email or display_name or avatar_url):
            return
        cache_key = f"{student_id}:{email}:{display_name}"
        if cache_key in self._synced_identities:
            return
        try:
            self._upsert(
                "students",
                {
                    "student_id": student_id,
                    "email": email or None,
                    "display_name": display_name or None,
                    "avatar_url": avatar_url or None,
                    "auth_provider": auth_provider,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                },
                on_conflict="student_id",
            )
            self._known_students.add(student_id)
            self._synced_identities.add(cache_key)
        except Exception as exc:
            log.warning("Supabase upsert_student_identity failed (%s)", exc)

    def get_student_state(self, student_id: str) -> StudentProfile:
        try:
            def _get_student():
                r = self._client.get(
                    self._table_url("students"),
                    params={
                        "student_id": f"eq.{student_id}",
                        "select": "student_id,total_xp,error_streak,current_level,affect_state,bottleneck_concept_id",
                        "limit": "1",
                    },
                )
                r.raise_for_status()
                return r.json()

            def _get_mastery():
                r = self._client.get(
                    self._table_url("student_mastery"),
                    params={
                        "student_id": f"eq.{student_id}",
                        "select": "concept_id,mastery_score",
                        "order": "concept_id.asc",
                    },
                )
                r.raise_for_status()
                return r.json()

            def _get_turns():
                r = self._client.get(
                    self._table_url("interaction_turns"),
                    params={
                        "student_id": f"eq.{student_id}",
                        "select": "turn_timestamp,prompt_text,concept_id,is_step_correct,csi_score,lis_score,prompt_level,xp_awarded,affect_state,rl_action_type",
                        "order": "turn_timestamp.desc,id.desc",
                        "limit": str(MAX_HISTORY),
                    },
                )
                r.raise_for_status()
                return r.json()

            # Execute all 3 independent table reads concurrently over keep-alive connections
            with ThreadPoolExecutor(max_workers=3) as pool:
                f_student = pool.submit(_get_student)
                f_mastery = pool.submit(_get_mastery)
                f_turns = pool.submit(_get_turns)
                rows = f_student.result()
                if not rows:
                    return create_cold_start_profile(student_id)
                student_row = rows[0]
                mastery_rows = f_mastery.result()
                turn_rows = list(reversed(f_turns.result()))

            self._known_students.add(student_id)
            mastery = [COLD_START_MASTERY] * NUM_CONCEPTS
            for mrow in mastery_rows:
                cid = int(mrow["concept_id"])
                if 0 <= cid < NUM_CONCEPTS:
                    mastery[cid] = float(mrow["mastery_score"])

            history = [
                HistoryEntry(
                    timestamp=str(t["turn_timestamp"]),
                    prompt=str(t["prompt_text"]),
                    concept_id=int(t["concept_id"]),
                    concept_name=CONCEPT_NAMES.get(int(t["concept_id"]), f"CONCEPT_{t['concept_id']}"),
                    is_step_correct=int(t["is_step_correct"]),
                    csi_score=float(t["csi_score"]),
                    lis_score=float(t["lis_score"]),
                    prompt_level=int(t["prompt_level"]),
                    xp_awarded=int(t["xp_awarded"]),
                    affect_state=AffectState(t["affect_state"]),
                    rl_action_type=RLAction(t["rl_action_type"]),
                )
                for t in turn_rows
            ]

            b_id = student_row.get("bottleneck_concept_id")
            return StudentProfile(
                student_id=student_id,
                total_xp=int(student_row.get("total_xp", 0)),
                error_streak=int(student_row.get("error_streak", 0)),
                mastery_vector=mastery,
                current_level=int(student_row["current_level"]) if student_row.get("current_level") is not None else None,
                bottleneck_concept_id=int(b_id) if b_id is not None else None,
                bottleneck_concept_name=CONCEPT_NAMES.get(int(b_id)) if b_id is not None else None,
                affect_state=AffectState(student_row.get("affect_state", "confident")),
                history=history,
            )
        except Exception as exc:
            log.warning("Supabase get_student_state failed (%s); returning cold start profile", exc)
            return create_cold_start_profile(student_id)

    def update_student_state(
        self,
        student_id_or_profile: str | StudentProfile,
        new_mastery: list[float] | None = None,
        xp_awarded: int = 0,
        is_step_correct: int = -1,
        history_entry: HistoryEntry | dict[str, Any] | None = None,
        current_level: int | None = None,
        bottleneck_concept_id: int | None = None,
        bottleneck_concept_name: str | None = None,
        affect_state: AffectState | str | None = None,
    ) -> StudentProfile:
        latest_entry: HistoryEntry | None = None
        if isinstance(student_id_or_profile, StudentProfile):
            profile = student_id_or_profile
            profile.history = profile.history[-MAX_HISTORY:]
            if profile.history:
                latest_entry = profile.history[-1]
        else:
            profile = self.get_student_state(student_id_or_profile)
            prev_len = len(profile.history)
            apply_student_update(
                profile,
                new_mastery=new_mastery,
                xp_awarded=xp_awarded,
                is_step_correct=is_step_correct,
                history_entry=history_entry,
                current_level=current_level,
                bottleneck_concept_id=bottleneck_concept_id,
                bottleneck_concept_name=bottleneck_concept_name,
                affect_state=affect_state,
            )
            if len(profile.history) > prev_len:
                latest_entry = profile.history[-1]

        now_iso = datetime.now(timezone.utc).isoformat()
        try:
            # 1. Upsert parent student row first (satisfies FK)
            self._upsert(
                "students",
                {
                    "student_id": profile.student_id,
                    "total_xp": profile.total_xp,
                    "error_streak": profile.error_streak,
                    "current_level": profile.current_level if profile.current_level is not None else 1,
                    "affect_state": (
                        profile.affect_state.value
                        if isinstance(profile.affect_state, AffectState)
                        else str(profile.affect_state or "confident")
                    ),
                    "bottleneck_concept_id": profile.bottleneck_concept_id,
                    "updated_at": now_iso,
                },
                on_conflict="student_id",
            )
            self._known_students.add(profile.student_id)

            # 2. Upsert mastery rows & insert new turn in parallel
            mastery_rows = [
                {
                    "student_id": profile.student_id,
                    "concept_id": cid,
                    "mastery_score": float(score),
                    "updated_at": now_iso,
                }
                for cid, score in enumerate(profile.mastery_vector[:NUM_CONCEPTS])
            ]
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_m = pool.submit(self._upsert, "student_mastery", mastery_rows, "student_id,concept_id")
                f_t = None
                if latest_entry is not None:
                    is_photo = "[From uploaded photo]:" in latest_entry.prompt
                    f_t = pool.submit(
                        self._insert,
                        "interaction_turns",
                        {
                            "student_id": profile.student_id,
                            "turn_timestamp": latest_entry.timestamp or now_iso,
                            "prompt_text": latest_entry.prompt,
                            "input_mode": "photo" if is_photo else "text",
                            "concept_id": latest_entry.concept_id,
                            "is_step_correct": latest_entry.is_step_correct,
                            "csi_score": float(latest_entry.csi_score),
                            "lis_score": float(latest_entry.lis_score),
                            "prompt_level": int(latest_entry.prompt_level),
                            "xp_awarded": int(latest_entry.xp_awarded),
                            "affect_state": (
                                latest_entry.affect_state.value
                                if isinstance(latest_entry.affect_state, AffectState)
                                else str(latest_entry.affect_state)
                            ),
                            "rl_action_type": (
                                latest_entry.rl_action_type.value
                                if isinstance(latest_entry.rl_action_type, RLAction)
                                else str(latest_entry.rl_action_type)
                            ),
                            "bottleneck_concept_id": profile.bottleneck_concept_id,
                        },
                    )
                f_m.result()
                if f_t is not None:
                    f_t.result()
        except Exception as exc:
            log.warning("Supabase update_student_state write failed (%s)", exc)
        return profile

    def reset_student_state(self, student_id: str) -> StudentProfile:
        try:
            def _del(table: str) -> None:
                r = self._client.delete(self._table_url(table), params={"student_id": f"eq.{student_id}"})
                r.raise_for_status()

            with ThreadPoolExecutor(max_workers=3) as pool:
                futs = [pool.submit(_del, t) for t in ("student_mastery", "interaction_turns", "glasskt_trajectories")]
                for f in futs:
                    f.result()

            patch_resp = self._client.patch(
                self._table_url("students"),
                headers={"Prefer": "return=minimal"},
                params={"student_id": f"eq.{student_id}"},
                json={
                    "total_xp": COLD_START_XP,
                    "error_streak": COLD_START_ERROR_STREAK,
                    "current_level": 1,
                    "affect_state": "confident",
                    "bottleneck_concept_id": None,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            patch_resp.raise_for_status()
        except Exception as exc:
            log.warning("Supabase reset_student_state failed (%s)", exc)
        return create_cold_start_profile(student_id)

    def get_engine_history(self, student_id: str) -> list[dict[str, Any]]:
        try:
            resp = self._client.get(
                self._table_url("glasskt_trajectories"),
                params={
                    "student_id": f"eq.{student_id}",
                    "select": "concept_id,required_concept_ids,correct,difficulty",
                    "order": "step_index.asc",
                },
            )
            resp.raise_for_status()
            return [
                {
                    "concept_id": int(r["concept_id"]),
                    "required_concept_ids": list(r.get("required_concept_ids") or []),
                    "correct": int(r["correct"]),
                    "difficulty": float(r.get("difficulty", 0.5)),
                }
                for r in resp.json()
            ]
        except Exception as exc:
            log.warning("Supabase get_engine_history failed (%s); returning empty history", exc)
            return []

    def set_engine_history(self, student_id: str, history: list[dict[str, Any]]) -> None:
        if not history:
            return
        try:
            if student_id not in self._known_students:
                self._upsert(
                    "students",
                    {"student_id": student_id, "updated_at": datetime.now(timezone.utc).isoformat()},
                    on_conflict="student_id",
                )
                self._known_students.add(student_id)
            del_resp = self._client.delete(
                self._table_url("glasskt_trajectories"),
                params={"student_id": f"eq.{student_id}"},
            )
            del_resp.raise_for_status()

            rows = [
                {
                    "student_id": student_id,
                    "step_index": idx,
                    "concept_id": int(h["concept_id"]),
                    "required_concept_ids": [int(c) for c in (h.get("required_concept_ids") or [])],
                    "correct": int(h["correct"]),
                    "difficulty": float(h.get("difficulty", 0.5)),
                }
                for idx, h in enumerate(history)
                if int(h.get("correct", -1)) in (0, 1)
            ]
            if rows:
                self._insert("glasskt_trajectories", rows)
        except Exception as exc:
            log.warning("Supabase set_engine_history failed (%s)", exc)


def create_state_store(
    redis_url: str | None = None,
    supabase_url: str | None = None,
    supabase_key: str | None = None,
) -> BaseStateStore:
    """Create state store instance.

    Priority: Supabase (PostgreSQL) -> Redis -> In-Memory fallback.
    """
    if supabase_url and supabase_url.strip() and supabase_key and supabase_key.strip():
        try:
            return SupabaseStateStore(supabase_url.strip(), supabase_key.strip())
        except Exception as exc:
            log.warning("Supabase connection failed (%s); checking Redis/in-memory fallback", exc)
    if redis_url and redis_url.strip():
        try:
            return RedisStateStore(redis_url.strip())
        except Exception as exc:
            log.warning("Redis connection failed (%s); falling back to in-memory state store", exc)
    return InMemoryStateStore()

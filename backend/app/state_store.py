"""Student state store supporting in-memory storage and Upstash Redis.

Key formats:
- Mastery & Profile: `student:{student_id}:mastery`
- GlassKT Engine History: `student:{student_id}:history` (JSON list of last 50 verified interactions)

Cold start: mastery_vector = [0.50] * 15, total_xp = 0, error_streak = 0, history = []
"""
import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional

import httpx

from shared.constants import (
    COLD_START_ERROR_STREAK,
    COLD_START_MASTERY,
    COLD_START_XP,
    NUM_CONCEPTS,
    AffectState,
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
    """Persistent PostgreSQL state store backed by Supabase PostgREST API."""

    def __init__(self, supabase_url: str, supabase_key: str, table: str = "student_states"):
        cleaned = supabase_url.strip().rstrip("/")
        if cleaned.endswith("/rest/v1"):
            cleaned = cleaned[: -len("/rest/v1")]
        self.base_url = cleaned
        self.table = table
        self.rest_url = f"{self.base_url}/rest/v1/{self.table}"
        self.headers = {
            "apikey": supabase_key,
            "Authorization": f"Bearer {supabase_key}",
            "Content-Type": "application/json",
        }
        # Verify table reachability once on startup
        with httpx.Client(timeout=8.0) as client:
            resp = client.get(f"{self.rest_url}?select=student_id&limit=1", headers=self.headers)
            resp.raise_for_status()

    def _fetch_row(self, student_id: str, select: str = "profile_json,engine_history") -> dict[str, Any] | None:
        with httpx.Client(timeout=8.0) as client:
            resp = client.get(
                self.rest_url,
                headers=self.headers,
                params={"student_id": f"eq.{student_id}", "select": select, "limit": "1"},
            )
            resp.raise_for_status()
            rows = resp.json()
            return rows[0] if rows else None

    def _upsert_row(self, payload: dict[str, Any]) -> None:
        headers = {**self.headers, "Prefer": "resolution=merge-duplicates,return=minimal"}
        with httpx.Client(timeout=8.0) as client:
            resp = client.post(
                self.rest_url,
                headers=headers,
                params={"on_conflict": "student_id"},
                json=payload,
            )
            resp.raise_for_status()

    def get_student_state(self, student_id: str) -> StudentProfile:
        try:
            row = self._fetch_row(student_id, select="profile_json")
            if not row or not row.get("profile_json"):
                return create_cold_start_profile(student_id)
            return StudentProfile.model_validate(row["profile_json"])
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
        if isinstance(student_id_or_profile, StudentProfile):
            profile = student_id_or_profile
            profile.history = profile.history[-MAX_HISTORY:]
        else:
            profile = self.get_student_state(student_id_or_profile)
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

        try:
            self._upsert_row(
                {
                    "student_id": profile.student_id,
                    "profile_json": profile.model_dump(mode="json"),
                    "total_xp": profile.total_xp,
                    "current_level": profile.current_level if profile.current_level is not None else 1,
                    "bottleneck_concept_id": profile.bottleneck_concept_id,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            )
        except Exception as exc:
            log.warning("Supabase update_student_state write failed (%s)", exc)
        return profile

    def reset_student_state(self, student_id: str) -> StudentProfile:
        try:
            with httpx.Client(timeout=8.0) as client:
                resp = client.delete(
                    self.rest_url,
                    headers=self.headers,
                    params={"student_id": f"eq.{student_id}"},
                )
                resp.raise_for_status()
        except Exception as exc:
            log.warning("Supabase reset_student_state failed (%s)", exc)
        return create_cold_start_profile(student_id)

    def get_engine_history(self, student_id: str) -> list[dict[str, Any]]:
        try:
            row = self._fetch_row(student_id, select="engine_history")
            if not row:
                return []
            hist = row.get("engine_history")
            return list(hist) if isinstance(hist, list) else []
        except Exception as exc:
            log.warning("Supabase get_engine_history failed (%s); returning empty history", exc)
            return []

    def set_engine_history(self, student_id: str, history: list[dict[str, Any]]) -> None:
        try:
            existing = self._fetch_row(student_id, select="student_id,profile_json")
            payload: dict[str, Any] = {
                "student_id": student_id,
                "engine_history": history,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            if not existing:
                payload["profile_json"] = create_cold_start_profile(student_id).model_dump(mode="json")
            self._upsert_row(payload)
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

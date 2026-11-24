"""Unit tests for normalized 5-table SupabaseStateStore."""
from unittest.mock import patch

from backend.app.state_store import InMemoryStateStore, SupabaseStateStore, create_state_store
from shared.constants import AffectState, RLAction
from shared.schemas import HistoryEntry


class _FakeResponse:
    def __init__(self, status_code=200, json_data=None):
        self.status_code = status_code
        self._json = json_data if json_data is not None else []

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._json


def test_normalized_supabase_store_crud_roundtrip():
    db: dict[str, list[dict]] = {
        "students": [],
        "student_mastery": [],
        "interaction_turns": [],
        "glasskt_trajectories": [],
    }

    def _table_from_url(url: str) -> str:
        return url.split("/rest/v1/")[-1].split("?")[0]

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, headers=None, params=None):
            tbl = _table_from_url(url)
            if not params or "student_id" not in params:
                return _FakeResponse(200, [])
            sid = params["student_id"].removeprefix("eq.")
            rows = [r for r in db[tbl] if r.get("student_id") == sid]
            if tbl == "interaction_turns":
                rows = list(reversed(rows))
            return _FakeResponse(200, rows)

        def post(self, url, headers=None, params=None, json=None):
            tbl = _table_from_url(url)
            items = json if isinstance(json, list) else [json]
            on_conflict = (params or {}).get("on_conflict", "")
            keys = [k.strip() for k in on_conflict.split(",") if k.strip()]
            for item in items:
                if keys:
                    existing = next((r for r in db[tbl] if all(r.get(k) == item.get(k) for k in keys)), None)
                    if existing:
                        existing.update(item)
                    else:
                        db[tbl].append(dict(item))
                else:
                    db[tbl].append(dict(item))
            return _FakeResponse(201, [])

        def patch(self, url, headers=None, params=None, json=None):
            tbl = _table_from_url(url)
            sid = params["student_id"].removeprefix("eq.")
            for r in db[tbl]:
                if r.get("student_id") == sid:
                    r.update(json)
            return _FakeResponse(204, [])

        def delete(self, url, headers=None, params=None):
            tbl = _table_from_url(url)
            sid = params["student_id"].removeprefix("eq.")
            db[tbl] = [r for r in db[tbl] if r.get("student_id") != sid]
            return _FakeResponse(204, [])

    with patch("backend.app.state_store.httpx.Client", FakeClient):
        store = SupabaseStateStore("https://demo.supabase.co/rest/v1", "sb_secret_test")

        # Persist OAuth identity
        store.upsert_student_identity("g_101", email="aarav@school.edu", display_name="Aarav", avatar_url="https://img")
        assert db["students"][0]["email"] == "aarav@school.edu"

        # Update with a photo-transcribed turn (no raw image stored)
        entry = HistoryEntry(
            timestamp="2026-11-24T14:00:00+00:00",
            prompt="[From uploaded photo]: x^2 - 5x + 6 = 0",
            concept_id=2,
            concept_name="QUAD_FACTORIZATION",
            is_step_correct=1,
            csi_score=0.85,
            lis_score=0.10,
            prompt_level=3,
            xp_awarded=55,
            affect_state=AffectState.CONFIDENT,
            rl_action_type=RLAction.ADVANCE_TOPIC,
        )
        new_vec = [0.5] * 15
        new_vec[2] = 0.72
        store.update_student_state(
            "g_101",
            new_mastery=new_vec,
            xp_awarded=55,
            is_step_correct=1,
            history_entry=entry,
            current_level=3,
            bottleneck_concept_id=2,
            affect_state=AffectState.CONFIDENT,
        )
        assert len(db["student_mastery"]) == 15
        assert db["interaction_turns"][0]["input_mode"] == "photo"

        loaded = store.get_student_state("g_101")
        assert loaded.total_xp == 55
        assert loaded.mastery_vector[2] == 0.72
        assert len(loaded.history) == 1

        # GlassKT trajectory
        store.set_engine_history("g_101", [{"concept_id": 2, "required_concept_ids": [0, 1, 2], "correct": 1, "difficulty": 0.5}])
        assert store.get_engine_history("g_101") == [
            {"concept_id": 2, "required_concept_ids": [0, 1, 2], "correct": 1, "difficulty": 0.5}
        ]

        # Reset clears child tables and zeroes KPIs while keeping student email
        reset_prof = store.reset_student_state("g_101")
        assert reset_prof.total_xp == 0
        assert db["student_mastery"] == []
        assert db["interaction_turns"] == []
        assert db["glasskt_trajectories"] == []
        assert db["students"][0]["email"] == "aarav@school.edu"


def test_create_state_store_falls_back_on_bad_supabase():
    with patch("backend.app.state_store.SupabaseStateStore", side_effect=RuntimeError("offline")):
        store = create_state_store(
            redis_url="",
            supabase_url="https://bad.supabase.co",
            supabase_key="bad-key",
        )
        assert isinstance(store, InMemoryStateStore)

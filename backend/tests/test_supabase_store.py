"""Unit tests for SupabaseStateStore (PostgREST CRUD + fallback)."""
from unittest.mock import MagicMock, patch

from backend.app.state_store import InMemoryStateStore, SupabaseStateStore, create_state_store
from shared.schemas import StudentProfile


class _FakeResponse:
    def __init__(self, status_code=200, json_data=None):
        self.status_code = status_code
        self._json = json_data if json_data is not None else []

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._json


def test_supabase_store_crud_roundtrip():
    rows: dict[str, dict] = {}

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, headers=None, params=None):
            if not params:
                return _FakeResponse(200, [])
            sid = params["student_id"].removeprefix("eq.")
            if sid in rows:
                return _FakeResponse(200, [rows[sid]])
            return _FakeResponse(200, [])

        def post(self, url, headers=None, params=None, json=None):
            sid = json["student_id"]
            existing = rows.get(sid, {})
            rows[sid] = {**existing, **json}
            return _FakeResponse(201, [])

        def delete(self, url, headers=None, params=None):
            sid = params["student_id"].removeprefix("eq.")
            rows.pop(sid, None)
            return _FakeResponse(204, [])

    with patch("backend.app.state_store.httpx.Client", FakeClient):
        store = SupabaseStateStore("https://demo.supabase.co", "service-key")

        # Cold start
        cold = store.get_student_state("g_101")
        assert cold.total_xp == 0
        assert len(cold.mastery_vector) == 15

        # Update & persist
        updated = store.update_student_state("g_101", xp_awarded=45, is_step_correct=1)
        assert updated.total_xp == 45
        loaded = store.get_student_state("g_101")
        assert loaded.total_xp == 45

        # Engine history
        store.set_engine_history("g_101", [{"concept_id": 2, "correct": 1}])
        assert store.get_engine_history("g_101") == [{"concept_id": 2, "correct": 1}]

        # Reset clears row
        reset_prof = store.reset_student_state("g_101")
        assert reset_prof.total_xp == 0
        assert "g_101" not in rows


def test_create_state_store_falls_back_on_bad_supabase():
    with patch("backend.app.state_store.SupabaseStateStore", side_effect=RuntimeError("offline")):
        store = create_state_store(
            redis_url="",
            supabase_url="https://bad.supabase.co",
            supabase_key="bad-key",
        )
        assert isinstance(store, InMemoryStateStore)

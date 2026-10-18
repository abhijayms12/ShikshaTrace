from backend.app.config import get_settings
from backend.app.main import create_app
from backend.app.state_store import InMemoryStateStore
from fastapi.testclient import TestClient


def test_in_memory_store_round_trip():
    store = InMemoryStateStore()
    p = store.load("a")
    p.total_xp = 10
    store.save(p)
    assert store.load("a").total_xp == 10
    assert store.reset("a").total_xp == 0


def test_demo_mode_survives_unavailable_real_modules(monkeypatch):
    for flag in ("USE_REAL_EVALUATOR", "USE_REAL_GLASSKT", "USE_REAL_PATHFORGE"):
        monkeypatch.setenv(flag, "true")
    monkeypatch.setenv("DEMO_MODE", "true")
    assert get_settings().demo_mode
    c = TestClient(create_app())
    r = c.post("/api/v1/evaluate-prompt", json={
        "student_id": "stu_demo", "current_prompt": "Which term of 21, 18, 15... is -81? full solution fast",
    })
    assert r.status_code == 200 and r.json()["identified_concept_id"] == 8

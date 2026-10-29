from backend.app.config import Settings, get_settings
from backend.app.main import create_app
from backend.app.state_store import InMemoryStateStore, create_cold_start_profile
from fastapi.testclient import TestClient
from shared.constants import AffectState


def test_in_memory_store_round_trip():
    store = InMemoryStateStore()
    p = store.load("a")
    p.total_xp = 10
    store.save(p)
    assert store.load("a").total_xp == 10
    assert store.reset("a").total_xp == 0


def test_state_store_contract_methods():
    store = InMemoryStateStore()

    # 1. Cold start verification
    p = store.get_student_state("stu_test_contract")
    assert p.student_id == "stu_test_contract"
    assert p.mastery_vector == [0.50] * 15
    assert p.total_xp == 0
    assert p.error_streak == 0
    assert p.history == []

    # 2. Step wrong (0): increment error streak and update mastery
    new_m = [0.4] * 15
    p1 = store.update_student_state(
        "stu_test_contract",
        new_mastery=new_m,
        xp_awarded=10,
        is_step_correct=0,
        affect_state=AffectState.CONFUSED,
    )
    assert p1.error_streak == 1
    assert p1.mastery_vector == new_m
    assert p1.total_xp == 10

    # 3. Step unverifiable (-1): DO NOT update mastery or error streak, but add XP
    p2 = store.update_student_state(
        "stu_test_contract",
        new_mastery=[0.1] * 15,
        xp_awarded=5,
        is_step_correct=-1,
    )
    assert p2.error_streak == 1  # streak preserved
    assert p2.mastery_vector == new_m  # mastery untouched
    assert p2.total_xp == 15

    # 4. Step correct (1): reset error streak
    p3 = store.update_student_state(
        "stu_test_contract",
        new_mastery=[0.8] * 15,
        xp_awarded=40,
        is_step_correct=1,
    )
    assert p3.error_streak == 0
    assert p3.mastery_vector == [0.8] * 15
    assert p3.total_xp == 55

    # 5. Reset student
    p_reset = store.reset_student_state("stu_test_contract")
    assert p_reset.total_xp == 0
    assert p_reset.error_streak == 0
    assert p_reset.mastery_vector == [0.50] * 15


def test_settings_fields():
    settings = Settings()
    assert hasattr(settings, "USE_REAL_EVALUATOR")
    assert hasattr(settings, "USE_REAL_GLASSKT")
    assert hasattr(settings, "USE_REAL_PATHFORGE")
    assert hasattr(settings, "DEMO_MODE")
    assert hasattr(settings, "REDIS_URL")
    assert hasattr(settings, "DATA_DIR")
    assert hasattr(settings, "HOST")
    assert hasattr(settings, "PORT")
    assert settings.DATA_DIR == "data"
    assert settings.PORT == 8000


def test_app_metadata_and_title():
    app = create_app()
    assert app.title == "ShikshaTrace Socratic Companion Backend"


def test_demo_mode_survives_unavailable_real_modules(monkeypatch):
    for flag in ("USE_REAL_EVALUATOR", "USE_REAL_GLASSKT", "USE_REAL_PATHFORGE"):
        monkeypatch.setenv(flag, "true")
    monkeypatch.setenv("DEMO_MODE", "true")
    assert get_settings().demo_mode
    c = TestClient(create_app())
    r = c.post(
        "/api/v1/evaluate-prompt",
        json={
            "student_id": "stu_demo",
            "current_prompt": "Which term of 21, 18, 15... is -81? full solution fast",
        },
    )
    assert r.status_code == 200 and r.json()["identified_concept_id"] == 8


def test_engine_history_round_trip_and_reset():
    store = InMemoryStateStore()
    student_id = "stu_glasskt_history_test"

    # Initial cold start history must be empty
    assert store.get_engine_history(student_id) == []

    # Store verified interaction history
    sample_history = [
        {
            "concept_id": 8,
            "required_concept_ids": [8, 7],
            "correct": 1,
            "difficulty": 0.0,
            "steps_since_last": 0,
        },
        {
            "concept_id": 12,
            "required_concept_ids": [12, 10],
            "correct": 0,
            "difficulty": 0.2,
            "steps_since_last": 1,
        },
    ]
    store.set_engine_history(student_id, sample_history)
    loaded = store.get_engine_history(student_id)
    assert loaded == sample_history

    # Reset clears engine history as well
    store.reset_student_state(student_id)
    assert store.get_engine_history(student_id) == []


def test_pipeline_engine_history_integration():
    client = TestClient(create_app())
    student_id = "stu_pipeline_test"

    # Turn 1
    r1 = client.post(
        "/api/v1/evaluate-prompt",
        json={
            "student_id": student_id,
            "current_prompt": "For the quadratic equation x^2 - 5x + 6 = 0, what are the factors?",
        },
    )
    assert r1.status_code == 200
    data1 = r1.json()
    assert "updated_mastery_vector" in data1
    assert "bottleneck_concept_id" in data1

    # Reset student clears session
    r_reset = client.post(f"/api/v1/student/{student_id}/reset")
    assert r_reset.status_code == 200
    reset_data = r_reset.json()
    assert reset_data["total_xp"] == 0
    assert reset_data["mastery_vector"] == [0.50] * 15


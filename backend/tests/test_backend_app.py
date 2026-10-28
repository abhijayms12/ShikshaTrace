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

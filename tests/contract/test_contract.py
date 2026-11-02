"""Contract tests: run with plain `pytest` from the repo root."""
import pytest
from pydantic import ValidationError

from shared.concepts import CONCEPTS, load_q_matrix, with_prerequisites
from shared.constants import (
    RLAction,
    compute_level,
    compute_xp,
    mastery_key,
)
from shared.schemas import EvaluateResponse, EvaluatorOutput, StudentProfile

EXPECTED_NAMES = [
    "QUAD_STD_FORM", "QUAD_SIGN_RULES", "QUAD_FACTORIZATION", "QUAD_DISCRIMINANT", "QUAD_FORMULA",
    "AP_COMMON_DIFF", "AP_NEG_FRAC_DIFF", "AP_NTH_TERM", "AP_FIND_N", "AP_SUM_FORMULA",
    "COORD_DISTANCE", "COORD_COLLINEARITY", "COORD_SECTION_PAIRING", "COORD_FIND_RATIO", "COORD_MIDPOINT",
]


def evaluate(client, student_id, prompt):
    r = client.post("/api/v1/evaluate-prompt", json={
        "student_id": student_id, "current_prompt": prompt, "chat_history_summary": "",
    })
    assert r.status_code == 200, r.text
    return r.json()


def profile(client, student_id):
    return client.get(f"/api/v1/student/{student_id}/profile").json()


# ---- concepts ----
def test_15_concepts_with_locked_ids():
    assert [c[0] for c in CONCEPTS] == list(range(15))
    assert [c[1] for c in CONCEPTS] == EXPECTED_NAMES


def test_q_matrix_matches_concepts():
    q = load_q_matrix()
    assert sorted(q) == list(range(15))
    for cid, name in CONCEPTS:
        assert q[cid]["name"] == name
        assert q[cid]["common_misconception"] and q[cid]["socratic_guiding_question"]
        assert all(0 <= p < 15 and p != cid for p in q[cid]["prerequisites"])


def test_bottleneck_search_includes_prerequisites():
    assert set(with_prerequisites([8], depth=2)) >= {8, 7, 6, 5}


# ---- XP and levels ----
def test_xp_handbook_examples():
    assert compute_xp(3, 0.88, 0.12) == 56  # example 1: 40 + 17 - 1
    assert compute_xp(1, 0.20, 0.95) == 5   # example 2: formula gives 0, floor applies


def test_xp_floor_and_base_tiers():
    assert compute_xp(1, 0.0, 1.0) == 5
    assert compute_xp(2, 0.5, 0.0) == 25 + 10
    assert compute_xp(4, 0.95, 0.05) == 60 + 19 - 0


@pytest.mark.parametrize("csi,lis,hyp,level", [
    (0.80, 0.60, False, 1),   # LIS >= 0.60
    (0.80, 0.59, False, 2),   # just under the LIS 0.60 cutoff, but LIS >= 0.30
    (0.29, 0.00, False, 1),   # CSI < 0.30
    (0.30, 0.50, False, 2),
    (0.71, 0.29, False, 3),
    (0.70, 0.10, False, 2),   # CSI must be > 0.70
    (0.80, 0.30, False, 2),   # LIS must be < 0.30
    (0.90, 0.10, True, 4),
    (0.90, 0.10, False, 3),   # no hypothesis -> not level 4
    (0.89, 0.10, True, 3),
    (0.90, 0.11, True, 3),
])
def test_level_thresholds(csi, lis, hyp, level):
    assert compute_level(csi, lis, hyp) == level


# ---- cold start ----
def test_cold_start_defaults():
    p = StudentProfile(student_id="stu_new")
    assert p.mastery_vector == [0.5] * 15 and p.total_xp == 0 and p.error_streak == 0


def test_cold_start_via_api(client):
    p = profile(client, "stu_cold")
    assert p["mastery_vector"] == [0.5] * 15
    assert p["total_xp"] == 0 and p["error_streak"] == 0 and p["history"] == []


def test_redis_key_format():
    assert mastery_key("stu_101") == "student:stu_101:mastery"


# ---- response schema ----
def test_mock_pipeline_response_is_schema_valid(client, example_1):
    body = evaluate(client, "stu_1", example_1)
    resp = EvaluateResponse.model_validate(body)
    assert len(resp.updated_mastery_vector) == 15
    assert all(0 <= m <= 1 for m in resp.updated_mastery_vector)
    assert 1 <= resp.prompt_level <= 4


def test_schema_rejects_bad_values():
    with pytest.raises(ValidationError):
        EvaluatorOutput(identified_concept_id=15, required_concept_ids=[], is_step_correct=1,
                        csi_score=0.5, lis_score=0.5, prompt_level=2, affect_state="confused")
    with pytest.raises(ValidationError):
        EvaluatorOutput(identified_concept_id=1, required_concept_ids=[], is_step_correct=2,
                        csi_score=0.5, lis_score=0.5, prompt_level=2, affect_state="confused")


def test_handbook_example_1(client, example_1):
    b = evaluate(client, "stu_ex1", example_1)
    assert b["identified_concept_id"] == 12 and b["identified_concept_name"] == "COORD_SECTION_PAIRING"
    assert b["csi_score"] == 0.88 and b["lis_score"] == 0.12
    assert b["prompt_level"] == 3 and b["affect_state"] == "confused"
    assert b["xp_awarded"] == 56 and b["total_xp"] == 56
    assert b["rl_action_type"] == RLAction.SOCRATIC_MISCONCEPTION_DRILL.value
    assert b["updated_mastery_vector"][12] < 0.5  # verified wrong step lowers mastery
    assert b["bottleneck_concept_id"] == 12


def test_handbook_example_2_guardrail(client, example_2):
    b = evaluate(client, "stu_ex2", example_2)
    assert b["identified_concept_id"] == 8
    assert b["prompt_level"] == 1 and b["affect_state"] == "frustrated"
    assert b["xp_awarded"] == 5
    assert b["lis_score"] > 0.85
    assert b["rl_action_type"] == RLAction.BLOCK_LEAKAGE_WITH_SCAFFOLD.value
    assert b["updated_mastery_vector"] == [0.5] * 15  # unverifiable: mastery not penalised


# ---- unverifiable step rule ----
def test_unverifiable_step_does_not_update_mastery_or_streak(client, example_1, example_2):
    evaluate(client, "stu_u", example_1)  # verified wrong -> streak 1
    before = profile(client, "stu_u")
    assert before["error_streak"] == 1
    evaluate(client, "stu_u", example_2)  # -1 -> no update
    after = profile(client, "stu_u")
    assert after["mastery_vector"] == before["mastery_vector"]
    assert after["error_streak"] == 1
    assert after["total_xp"] == before["total_xp"] + 5  # XP is still awarded


def test_error_streak_resets_on_verified_correct(client, example_1):
    evaluate(client, "stu_s", example_1)
    evaluate(client, "stu_s", example_1)
    assert profile(client, "stu_s")["error_streak"] == 2
    evaluate(client, "stu_s", "I did d = 18 - 21 = -3 and it matches the list, verified")
    assert profile(client, "stu_s")["error_streak"] == 0


# ---- tutor never gives the final answer ----
def test_instruction_forbids_final_answer(client, example_1, example_2):
    for prompt in (example_1, example_2):
        b = evaluate(client, "stu_f", prompt)
        assert "do not give the final answer" in b["pedagogical_instruction"].lower()


# ---- endpoints ----
def test_health_and_reset(client, example_1):
    assert client.get("/health").json() == {"status": "ok"}
    evaluate(client, "stu_r", example_1)
    assert profile(client, "stu_r")["total_xp"] > 0
    r = client.post("/api/v1/student/stu_r/reset")
    assert r.status_code == 200
    p = profile(client, "stu_r")
    assert p["total_xp"] == 0 and p["mastery_vector"] == [0.5] * 15 and p["history"] == []


def test_bad_request_rejected(client):
    r = client.post("/api/v1/evaluate-prompt", json={"student_id": "bad id!", "current_prompt": "hi"})
    assert r.status_code == 422

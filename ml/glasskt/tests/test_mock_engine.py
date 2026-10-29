"""Rules that belong to the rule-based mock only (the shared contract is in test_contract.py)."""
from glasskt import MockGlassKTEngine


def step(c, correct):
    return {"concept_id": c, "required_concept_ids": [c], "correct": correct, "difficulty": 0.0}


def test_first_answer_only_moves_its_own_concept():
    result = MockGlassKTEngine().update_and_diagnose([], step(0, 1))
    assert result["mastery_vector"][0] > 0.5
    assert result["mastery_vector"][1:] == [0.5] * 14


def test_blend_matches_the_closed_form_rule():
    engine, history = MockGlassKTEngine(), []
    for n in range(1, 8):
        result = engine.update_and_diagnose(history, step(3, 1))
        history = result["history"]
        w = min(1.0, n / 5)
        model = 1 - 0.5 * 0.9**n  # n right answers: the gap to 1.0 shrinks by 0.9 each time
        assert result["mastery_vector"][3] == round(0.5 * (1 - w) + model * w, 4)


def test_wrong_answer_still_reports_lowest_mastery():
    engine = MockGlassKTEngine()
    result = engine.update_and_diagnose([], step(5, 0))
    assert result["bottleneck_source"] == "lowest_mastery"

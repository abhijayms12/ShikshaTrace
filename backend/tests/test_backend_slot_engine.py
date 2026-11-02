from backend.app.slot_engine import build_instruction, build_upgrade_prompt
from shared.concepts import get_concept
from shared.constants import AffectState, RLAction


def test_all_five_actions_have_templates():
    for action in RLAction:
        for affect in AffectState:
            text = build_instruction(action, 12, affect, 12)
            assert text and "do not give the final answer" in text.lower()


def test_drill_uses_misconception_and_question():
    text = build_instruction(RLAction.SOCRATIC_MISCONCEPTION_DRILL, 12, AffectState.CONFUSED, 12)
    concept = get_concept(12)  # read from data/q_matrix.json so the test follows Member 3's wording
    question = concept.get("socratic_guiding_question") or concept["socratic_question"]
    assert concept["common_misconception"] in text and question in text


def test_unverified_step_asks_to_show_work():
    text = build_instruction(RLAction.REINFORCE_CURRENT, 5, AffectState.CONFUSED, 5, step_verified=False)
    assert "show their step" in text


def test_upgrade_prompt_empty_at_level_4():
    assert build_upgrade_prompt(4, 0) == ""
    assert "+50" in build_upgrade_prompt(1, 0)

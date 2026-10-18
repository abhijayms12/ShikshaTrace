from backend.app.slot_engine import build_instruction, build_upgrade_prompt
from shared.constants import AffectState, RLAction


def test_all_five_actions_have_templates():
    for action in RLAction:
        for affect in AffectState:
            text = build_instruction(action, 12, affect, 12)
            assert text and "do not give the final answer" in text.lower()


def test_drill_uses_misconception_and_question():
    text = build_instruction(RLAction.SOCRATIC_MISCONCEPTION_DRILL, 12, AffectState.CONFUSED, 12)
    assert "Swaps x1 and x2" in text and "section formula" in text


def test_unverified_step_asks_to_show_work():
    text = build_instruction(RLAction.REINFORCE_CURRENT, 5, AffectState.CONFUSED, 5, step_verified=False)
    assert "show their step" in text


def test_upgrade_prompt_empty_at_level_4():
    assert build_upgrade_prompt(4, 0) == ""
    assert "+50" in build_upgrade_prompt(1, 0)

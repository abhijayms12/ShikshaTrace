from ml.pathforge.mock import MockScheduler
from shared.constants import AffectState, RLAction


def test_returns_valid_action_for_every_state():
    s = MockScheduler()
    for affect in AffectState:
        for streak in range(0, 6):
            assert s.choose_action([0.5] * 15, 3, affect, streak) in set(RLAction)


def test_drill_after_wrong_step_when_confused():
    a = MockScheduler().choose_action([0.3] * 15, 3, AffectState.CONFUSED, 1)
    assert a == RLAction.SOCRATIC_MISCONCEPTION_DRILL


def test_advance_when_confident_and_mastered():
    a = MockScheduler().choose_action([0.9] * 15, 3, AffectState.CONFIDENT, 0)
    assert a == RLAction.ADVANCE_TOPIC

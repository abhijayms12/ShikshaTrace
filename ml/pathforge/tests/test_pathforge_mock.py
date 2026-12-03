import numpy as np

from ml.pathforge.env import CBSEStudentEnv
from ml.pathforge.mock import MockScheduler
from shared.constants import AffectState, RLAction


def test_environment_declares_pathforge_spaces():
    env = CBSEStudentEnv()

    assert env.observation_space.shape == (18,)
    assert env.observation_space.dtype == np.dtype(np.float32)
    assert np.all(env.observation_space.low == 0.0)
    assert np.all(env.observation_space.high == 1.0)
    assert env.action_space.n == len(RLAction) == 5


def test_reset_returns_valid_seeded_observation():
    env = CBSEStudentEnv()

    observation, info = env.reset(seed=17)
    repeated_observation, repeated_info = env.reset(seed=17)

    assert observation.shape == (18,)
    assert observation.dtype == np.dtype(np.float32)
    assert env.observation_space.contains(observation)
    assert info["student_type"] in {"struggling", "advanced"}
    assert 0 <= info["bottleneck_id"] < 15
    assert np.isclose(observation[15], info["bottleneck_id"] / 14)
    assert observation[16] in env.affect_codes
    np.testing.assert_array_equal(observation, repeated_observation)
    assert info == repeated_info
    assert observation[17] == 0.0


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

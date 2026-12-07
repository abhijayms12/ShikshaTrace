import numpy as np

from ml.pathforge.env import CBSEStudentEnv
from ml.pathforge.mock import MockScheduler
from shared.constants import AffectState, RL_ACTION_IDS, RLAction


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


def test_step_boosts_bottleneck_for_frustrated_student():
    env = CBSEStudentEnv()
    observation, _ = env.reset(seed=17)
    env._affect_code = 1.0
    env._mastery[env._bottleneck_id] = 0.4
    before = env._mastery.copy()

    result, reward, terminated, truncated, info = env.step(
        RL_ACTION_IDS[RLAction.SOCRATIC_MISCONCEPTION_DRILL]
    )

    target = env._bottleneck_id
    assert result.shape == observation.shape == (18,)
    assert np.isclose(env._mastery[target], before[target] + 0.12)
    assert np.count_nonzero(env._mastery != before) == 1
    assert np.isclose(env._affect_code, 0.67)
    assert np.isclose(info["mastery_gain"], 0.12)
    assert np.isclose(reward, 1.15)
    assert not terminated
    assert not truncated


def test_advance_below_threshold_does_not_increase_mastery():
    env = CBSEStudentEnv()
    env.reset(seed=9)
    target = env._bottleneck_id
    env._mastery[target] = 0.4
    env._affect_code = 0.66
    before = env._mastery.copy()

    observation, reward, terminated, truncated, _ = env.step(
        RL_ACTION_IDS[RLAction.ADVANCE_TOPIC]
    )

    np.testing.assert_array_equal(env._mastery, before)
    assert env._affect_code == 0.99
    assert np.isclose(reward, -0.05)
    assert observation[16] == np.float32(0.99)
    assert not terminated
    assert not truncated


def test_undefined_action_is_noop_and_advance_frustration_is_penalized():
    env = CBSEStudentEnv()
    env.reset(seed=3)
    env._mastery[env._bottleneck_id] = 0.7
    env._affect_code = 1.0
    before = env._mastery.copy()

    observation, reward, terminated, truncated, _ = env.step(1)

    np.testing.assert_array_equal(env._mastery, before)
    assert observation[16] == 1.0
    assert np.isclose(reward, -0.05)
    assert not terminated
    assert not truncated

    env._mastery[env._bottleneck_id] = 0.4
    observation, reward, terminated, truncated, _ = env.step(
        RL_ACTION_IDS[RLAction.ADVANCE_TOPIC]
    )
    assert env._affect_code == 1.0
    assert np.isclose(reward, -0.25)
    assert not terminated
    assert not truncated


def test_advance_penalty_applies_to_frustrated_student_above_mastery_threshold():
    env = CBSEStudentEnv()
    env.reset(seed=5)
    env._mastery[env._bottleneck_id] = 0.7
    env._affect_code = 1.0
    before = env._mastery.copy()

    _, reward, terminated, truncated, _ = env.step(
        RL_ACTION_IDS[RLAction.ADVANCE_TOPIC]
    )

    np.testing.assert_array_equal(env._mastery, before)
    assert np.isclose(reward, -0.25)
    assert not terminated
    assert not truncated


def test_step_rejects_invalid_action_and_step_before_reset():
    env = CBSEStudentEnv()

    with np.testing.assert_raises(RuntimeError):
        env.step(0)
    env.reset(seed=4)
    with np.testing.assert_raises(ValueError):
        env.step(5)


def test_step_terminates_when_average_mastery_reaches_target():
    env = CBSEStudentEnv()
    env.reset(seed=11)
    env._mastery.fill(env.mastery_target)

    _, _, terminated, truncated, _ = env.step(1)

    assert terminated
    assert not truncated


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

"""Contract tests for the PathForge simulator and inference wrapper."""
import sys
import types

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("gymnasium")

from ml.pathforge.env import CBSEStudentEnv, make_observation
from ml.pathforge.inference import PathForgeScheduler
from shared.constants import AffectState, RLAction


def test_environment_observation_and_action_contract():
    env = CBSEStudentEnv(seed=19)
    observation, info = env.reset(seed=19)
    target = env.bottleneck_id
    assert observation.shape == (18,)
    assert env.observation_space.contains(observation)
    assert 0.0 <= info["average_mastery"] <= 1.0

    observation, reward, terminated, truncated, info = env.step(4)
    assert observation.shape == (18,)
    assert env.observation_space.contains(observation)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert info["target_concept_id"] == target
    env.close()


def test_transition_hook_receives_verified_irt_interaction():
    seen = []

    def transition(mastery, concept_id, is_correct, difficulty):
        seen.append((concept_id, is_correct, difficulty))
        return mastery

    env = CBSEStudentEnv(seed=21, transition_model=transition)
    env.reset(seed=21)
    env.mastery[:] = 0.99
    env.bottleneck_id = 4
    env.step(1)
    assert len(seen) == 1
    assert seen[0][0] == 4
    assert seen[0][1] == 1
    assert -0.1 <= seen[0][2] <= 0.1
    env.close()


def test_runtime_observation_encoding():
    obs = make_observation([0.5] * 15, 7, AffectState.FRUSTRATED, 8)
    assert obs.shape == (18,)
    assert np.allclose(obs[:15], 0.5)
    assert obs[15] == pytest.approx(0.5)
    assert obs[16] == 1.0
    assert obs[17] == 1.0


def test_scheduler_loads_once_and_maps_prediction_to_shared_action(tmp_path, monkeypatch):
    model_file = tmp_path / "pathforge_ppo.zip"
    model_file.write_bytes(b"test model placeholder")
    calls = []

    class FakePPO:
        @classmethod
        def load(cls, path, device):
            calls.append((path, device))
            return cls()

        def predict(self, observation, deterministic):
            assert observation.shape == (18,)
            assert deterministic is True
            return np.asarray(4), None

    monkeypatch.setitem(sys.modules, "stable_baselines3", types.SimpleNamespace(PPO=FakePPO))
    scheduler = PathForgeScheduler(model_file)
    assert scheduler.choose_action([0.5] * 15, 7, AffectState.CONFUSED, 1) == RLAction.SOCRATIC_MISCONCEPTION_DRILL
    assert len(calls) == 1

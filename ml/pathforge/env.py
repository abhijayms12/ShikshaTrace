"""A small affect-aware CBSE student simulator for PathForge.

Gymnasium and NumPy are training extras; importing this module without them
still gives a useful installation error when constructing the environment.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

try:
    import gymnasium as gym
    import numpy as np
    from gymnasium import spaces
except ImportError:  # pragma: no cover - depends on optional training extras
    gym = None
    np = None
    spaces = None

from shared.constants import AffectState, NUM_CONCEPTS

_ROOT = Path(__file__).resolve().parents[2]
_Q_MATRIX = _ROOT / "data" / "q_matrix.json"
ACTION_COUNT = 5
MAX_EPISODE_STEPS = 200


def _prerequisites() -> list[list[int]]:
    with _Q_MATRIX.open(encoding="utf-8") as stream:
        data = json.load(stream)
    concepts = sorted(data["concepts"], key=lambda item: item["id"])
    if len(concepts) != NUM_CONCEPTS or [c["id"] for c in concepts] != list(range(NUM_CONCEPTS)):
        raise ValueError("q_matrix.json must define concept IDs 0 through 14")
    return [list(map(int, concept.get("prerequisites", []))) for concept in concepts]


class CBSEStudentEnv(gym.Env if gym else object):
    """Simulate a student and return observations compatible with the backend.

    ``transition_model`` can replace the IRT mastery update with a frozen
    GlassKT adapter. The simulator still draws a verified outcome with its
    IRT response model, then passes a copy of mastery, target concept ID,
    correctness (0/1), and difficulty to the adapter. It must return 15 values.
    """

    metadata = {"render_modes": []}

    def __init__(self, seed: int | None = None, max_episode_steps: int = MAX_EPISODE_STEPS,
                 transition_model: Callable | None = None, mask_affect: bool = False):
        if gym is None:
            raise ImportError("PathForge training requires gymnasium and numpy; install ml/pathforge/requirements.txt")
        super().__init__()
        self.action_space = spaces.Discrete(ACTION_COUNT)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(18,), dtype=np.float32)
        self.prerequisites = _prerequisites()
        self.max_episode_steps = int(max_episode_steps)
        self.transition_model = transition_model
        self.mask_affect = bool(mask_affect)
        self.np_random = np.random.default_rng(seed)
        self.mastery = np.full(NUM_CONCEPTS, .5, dtype=np.float32)
        self.bottleneck_id = 0
        self.affect_code = 0.0
        self.error_streak = 0
        self.steps = 0

    def _observation(self):
        return np.concatenate((self.mastery, np.array([
            self.bottleneck_id / 14.0, 0.0 if self.mask_affect else self.affect_code,
            min(self.error_streak, 5) / 5.0,
        ], dtype=np.float32))).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        # Cohort mixture from the handbook: struggling Beta(2,5), advanced Beta(5,2).
        advanced = bool(self.np_random.random() < .35)
        a, b = (5, 2) if advanced else (2, 5)
        self.mastery = self.np_random.beta(a, b, NUM_CONCEPTS).astype(np.float32)
        self.mastery = np.clip(self.mastery, .05, .95)
        self.bottleneck_id = int(np.argmin(self.mastery))
        self.affect_code = float(self.np_random.choice([0.0, 0.33, 0.66, 1.0], p=[.35, .15, .3, .2]))
        self.error_streak = 0
        self.steps = 0
        return self._observation(), {"average_mastery": float(self.mastery.mean())}

    def _target_concept(self, action: int) -> int:
        if action == 0:  # advance: next concept in the syllabus
            return min(NUM_CONCEPTS - 1, self.bottleneck_id + 1)
        if action == 2:  # review the weakest direct prerequisite, if available
            prereqs = self.prerequisites[self.bottleneck_id]
            return min(prereqs, key=lambda cid: self.mastery[cid]) if prereqs else self.bottleneck_id
        return self.bottleneck_id

    def step(self, action):
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"action must be in [0, {ACTION_COUNT - 1}]")
        before = self.mastery.copy()
        target = self._target_concept(action)
        frustrated = self.affect_code >= .99
        # Action 0 represents a hard next-topic problem.
        hard_penalty = .20 if action == 0 and frustrated else 0.0

        # IRT-like response probability combines current skill and teaching fit.
        fit = {0: -.10, 1: .12, 2: .10, 3: .06, 4: .16}[action]
        if action == 0 and self.mastery[target] < .50:
            fit = -.04  # advancing too early teaches little and frustrates
        if action in (2, 4) and self.affect_code >= .66:
            fit += .10
        difficulty = float(self.np_random.uniform(-.10, .10))
        p_correct = 1.0 / (1.0 + np.exp(-8.0 * (float(self.mastery[target]) - .5 + fit - difficulty)))
        correct = bool(self.np_random.random() < p_correct)
        if action == 0 and self.mastery[target] < .50:
            correct = False  # advancing below readiness gives no gain and raises frustration

        if self.transition_model is not None:
            updated = self.transition_model(before.copy(), target, int(correct), difficulty)
            updated = np.asarray(updated, dtype=np.float32)
            if updated.shape != (NUM_CONCEPTS,):
                raise ValueError("transition_model must return 15 mastery values")
            self.mastery = np.clip(updated, 0.0, 1.0)
        else:
            gain = (0.12 if action in (2, 4) and self.affect_code >= .66 else .08) if correct else -.025
            if action == 0 and before[target] < .50:
                gain = 0.0
            self.mastery[target] = np.clip(self.mastery[target] + gain, 0.0, 1.0)
        self.error_streak = 0 if correct else min(5, self.error_streak + 1)
        if correct and self.affect_code > 0:
            self.affect_code = max(0.0, self.affect_code - .20)
        elif not correct:
            self.affect_code = min(1.0, self.affect_code + .12)

        self.steps += 1
        self.bottleneck_id = int(np.argmin(self.mastery))
        gain = float((self.mastery - before).sum())
        reward = 10.0 * gain - .05 - hard_penalty
        terminated = bool(float(self.mastery.mean()) >= .85)
        truncated = bool(self.steps >= self.max_episode_steps and not terminated)
        info = {
            "average_mastery": float(self.mastery.mean()), "mastery_gain": gain,
            "target_concept_id": target, "frustrated": frustrated,
            "dropout_event": self.affect_code >= .99,
        }
        return self._observation(), float(reward), terminated, truncated, info


def make_observation(mastery, bottleneck_id, affect_state, error_streak):
    """Build the shared 18-float inference observation."""
    if np is None:
        raise ImportError("PathForge inference requires numpy")
    values = np.asarray(mastery, dtype=np.float32)
    if values.shape != (NUM_CONCEPTS,):
        raise ValueError(f"mastery must contain {NUM_CONCEPTS} values")
    if not 0 <= int(bottleneck_id) < NUM_CONCEPTS:
        raise ValueError("bottleneck_id must be between 0 and 14")
    state = AffectState(affect_state)
    affect = {
        AffectState.CONFIDENT: 0.0, AffectState.RUSHED: 0.33,
        AffectState.CONFUSED: 0.66, AffectState.FRUSTRATED: 1.0,
    }[state]
    return np.concatenate((np.clip(values, 0, 1), np.array([
        int(bottleneck_id) / 14.0, affect, min(max(int(error_streak), 0), 5) / 5.0,
    ], dtype=np.float32))).astype(np.float32)

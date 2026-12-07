"""CBSEStudentEnv Gymnasium environment (Member 2)."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from shared.constants import NUM_CONCEPTS, RL_ACTION_IDS, RLAction


class CBSEStudentEnv(gym.Env):
    """Student simulator with PathForge's observation and action spaces."""

    observation_size = NUM_CONCEPTS + 3
    affect_codes = (0.0, 0.33, 0.66, 1.0)
    mastery_gain = 0.12
    mastery_target = 0.85
    low_mastery_threshold = 0.50

    def __init__(self) -> None:
        super().__init__()
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.observation_size,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(len(RLAction))
        self._mastery = np.full(NUM_CONCEPTS, 0.5, dtype=np.float32)
        self._bottleneck_id = 0
        self._affect_code = 0.0
        self._error_streak = 0
        self._student_type = "struggling"
        self._has_reset = False

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)

        if self.np_random.random() < 0.5:
            self._student_type = "struggling"
            self._mastery = self.np_random.beta(2, 5, size=NUM_CONCEPTS).astype(
                np.float32
            )
        else:
            self._student_type = "advanced"
            self._mastery = self.np_random.beta(5, 2, size=NUM_CONCEPTS).astype(
                np.float32
            )

        self._bottleneck_id = int(self.np_random.integers(0, NUM_CONCEPTS))
        self._affect_code = float(self.np_random.choice(self.affect_codes))
        self._error_streak = 0
        self._has_reset = True

        return self._get_observation(), {
            "student_type": self._student_type,
            "bottleneck_id": self._bottleneck_id,
        }

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        if not self._has_reset:
            raise RuntimeError("Call reset() before step().")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action!r}")

        previous_mastery = self._mastery.copy()
        was_frustrated = self._affect_code == 1.0
        action_id = int(action)

        if (
            action_id
            in (
                RL_ACTION_IDS[RLAction.REVIEW_PREREQUISITE],
                RL_ACTION_IDS[RLAction.SOCRATIC_MISCONCEPTION_DRILL],
            )
            and self._affect_code in (0.66, 1.0)
        ):
            target = self._bottleneck_id
            self._mastery[target] = min(
                1.0, float(self._mastery[target]) + self.mastery_gain
            )
            self._affect_code = max(0.0, self._affect_code - 0.33)
        elif (
            action_id == RL_ACTION_IDS[RLAction.ADVANCE_TOPIC]
            and self._mastery[self._bottleneck_id] < self.low_mastery_threshold
        ):
            self._affect_code = min(1.0, self._affect_code + 0.33)

        mastery_gain = float(np.sum(self._mastery - previous_mastery))
        reward = 10.0 * mastery_gain - 0.05
        if action_id == RL_ACTION_IDS[RLAction.ADVANCE_TOPIC] and was_frustrated:
            reward -= 0.20

        terminated = float(np.mean(self._mastery)) >= self.mastery_target
        info = {
            "student_type": self._student_type,
            "bottleneck_id": self._bottleneck_id,
            "mastery_gain": mastery_gain,
        }
        return self._get_observation(), reward, terminated, False, info

    def _get_observation(self) -> np.ndarray:
        return np.concatenate(
            (
                self._mastery,
                np.asarray(
                    [
                        self._bottleneck_id / (NUM_CONCEPTS - 1),
                        self._affect_code,
                        min(self._error_streak, 5) / 5,
                    ],
                    dtype=np.float32,
                ),
            )
        )

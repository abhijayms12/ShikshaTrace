"""CBSEStudentEnv Gymnasium environment (Member 2)."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from shared.constants import NUM_CONCEPTS, RLAction


class CBSEStudentEnv(gym.Env):
    """Student simulator with PathForge's observation and action spaces."""

    observation_size = NUM_CONCEPTS + 3
    affect_codes = (0.0, 0.33, 0.66, 1.0)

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

        observation = np.concatenate(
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
        info = {
            "student_type": self._student_type,
            "bottleneck_id": self._bottleneck_id,
        }
        return observation, info

"""Low-latency PathForge policy adapter for the backend Scheduler protocol."""
from __future__ import annotations

from pathlib import Path

from shared.constants import AffectState, RLAction
from shared.constants import RL_ACTION_IDS
from ml.pathforge.env import make_observation

_ID_TO_ACTION = {value: action for action, value in RL_ACTION_IDS.items()}


class PathForgeScheduler:
    """Load an SB3 PPO model once, then make deterministic policy predictions."""

    def __init__(self, model_path: str | Path = "ml/pathforge/pathforge_ppo.zip"):
        path = Path(model_path)
        if not path.is_absolute():
            path = Path.cwd() / path
        if not path.is_file():
            raise FileNotFoundError(
                f"PathForge PPO weights not found at {path}. Run `python -m ml.pathforge.train` first."
            )
        try:
            from stable_baselines3 import PPO
        except ImportError as exc:
            raise ImportError("PathForge inference requires stable-baselines3; install ml/pathforge/requirements.txt") from exc
        self.model = PPO.load(str(path), device="cpu")

    def choose_action(self, mastery: list[float], bottleneck_id: int,
                      affect_state: AffectState, error_streak: int) -> RLAction:
        observation = make_observation(mastery, bottleneck_id, affect_state, error_streak)
        action_id, _ = self.model.predict(observation, deterministic=True)
        return _ID_TO_ACTION[int(action_id)]

"""Real PathForge scheduler (Member 2). Loads pathforge_ppo.zip and implements the Scheduler protocol.

TODO(member-2): load the PPO model once at init; build the 18-number observation
(15 masteries, bottleneck/14, affect code, min(streak,5)/5); predict deterministically in <5 ms.
"""
from shared.constants import AffectState, RLAction


class PathForgeScheduler:
    def __init__(self, model_path: str = "ml/pathforge/pathforge_ppo.zip"):
        raise NotImplementedError("TODO(member-2): load trained PPO model")

    def choose_action(
        self,
        mastery: list[float],
        bottleneck_id: int,
        affect_state: AffectState,
        error_streak: int,
    ) -> RLAction:
        raise NotImplementedError("TODO(member-2)")

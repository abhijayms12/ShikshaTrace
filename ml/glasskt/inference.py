"""Real GlassKT engine (Member 1). Loads glasskt_weights.pt and implements the MasteryEngine protocol.

TODO(member-1): load weights once at init; implement update_and_diagnose with
the same signature and rules as ml/glasskt/mock.py (-1 step -> mastery unchanged;
bottleneck search includes prerequisites up to 2 levels up).
"""
from shared.schemas import Interaction


class GlassKTEngine:
    def __init__(self, weights_path: str = "ml/glasskt/glasskt_weights.pt"):
        raise NotImplementedError("TODO(member-1): load trained GlassKT weights")

    def update_and_diagnose(
        self, mastery: list[float], interaction: Interaction
    ) -> tuple[list[float], int]:
        raise NotImplementedError("TODO(member-1)")

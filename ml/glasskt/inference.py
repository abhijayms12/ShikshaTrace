"""Real GlassKT engine (Member 1). Loads glasskt_weights.pt and implements the MasteryEngine protocol.

TODO(member-1): load weights once at init; implement update_and_diagnose with
the contract in ml/glasskt/CLAUDE.md (history + new_interaction dicts in, JSON-safe dict out).
"""


class GlassKTEngine:
    def __init__(self, weights_path: str = "ml/glasskt/glasskt_weights.pt"):
        raise NotImplementedError("TODO(member-1): load trained GlassKT weights")

    def update_and_diagnose(self, history: list[dict], new_interaction: dict) -> dict:
        raise NotImplementedError("TODO(member-1)")

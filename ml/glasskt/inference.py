"""Real GlassKT engine (Member 1). Loads glasskt_weights.pt and implements the MasteryEngine protocol.

TODO(member-1): load weights once at init; implement update_and_diagnose with
the contract in ml/glasskt/CLAUDE.md (history + new_interaction dicts in, JSON-safe dict out).
"""
from . import _bootstrap  # noqa: F401  (must run before the glasskt import)
from glasskt.interactions import fill_steps_since_last


class GlassKTEngine:
    def __init__(self, weights_path: str = "ml/glasskt/glasskt_weights.pt"):
        raise NotImplementedError("TODO(member-1): load trained GlassKT weights")

    def update_and_diagnose(self, history: list[dict], new_interaction: dict) -> dict:
        # steps_since_last is optional in the contract: fill it from the history first.
        verified = [h for h in history if h.get("correct") in (0, 1)]
        verified, new_interaction = fill_steps_since_last(verified, new_interaction)
        raise NotImplementedError("TODO(member-1)")

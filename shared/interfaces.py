"""Protocols every real module and every mock must satisfy."""
from typing import Protocol

from shared.constants import AffectState, RLAction
from shared.schemas import EvaluatorOutput


class PromptEvaluator(Protocol):
    """Member 3. Reads a prompt and returns the diagnosis."""

    def evaluate(self, current_prompt: str, chat_history_summary: str = "") -> EvaluatorOutput: ...


class MasteryEngine(Protocol):
    """Member 1. Updates the 15-number mastery vector and finds the bottleneck.

    The frozen contract lives in ml/glasskt/CLAUDE.md and wins over this docstring.
    Rules in short:
    - `history` is the last 50 verified interactions (dicts); the engine returns the new history.
    - If new_interaction["correct"] == -1, mastery and history come back unchanged.
    - The bottleneck search includes the concept's prerequisites (2 levels) from the Q-Matrix.
    """

    def update_and_diagnose(self, history: list[dict], new_interaction: dict) -> dict:
        """Returns {"mastery_vector", "bottleneck_concept_id", "bottleneck_source",
        "bottleneck_scores", "history"}; see ml/glasskt/CLAUDE.md."""
        ...


class Scheduler(Protocol):
    """Member 2. Picks one of the 5 teaching actions."""

    def choose_action(
        self,
        mastery: list[float],
        bottleneck_id: int,
        affect_state: AffectState,
        error_streak: int,
    ) -> RLAction: ...

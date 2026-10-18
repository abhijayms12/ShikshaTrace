"""Protocols every real module and every mock must satisfy."""
from typing import Protocol

from shared.constants import AffectState, RLAction
from shared.schemas import EvaluatorOutput, Interaction


class PromptEvaluator(Protocol):
    """Member 3. Reads a prompt and returns the diagnosis."""

    def evaluate(self, current_prompt: str, chat_history_summary: str = "") -> EvaluatorOutput: ...


class MasteryEngine(Protocol):
    """Member 1. Updates the 15-number mastery vector and finds the bottleneck.

    Rules:
    - If interaction.is_step_correct == -1, return the mastery unchanged.
    - The bottleneck search must include the concept's prerequisites from q_matrix.json.
    """

    def update_and_diagnose(
        self, mastery: list[float], interaction: Interaction
    ) -> tuple[list[float], int]:
        """Returns (new_mastery, bottleneck_concept_id)."""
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

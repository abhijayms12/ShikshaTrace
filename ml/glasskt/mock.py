"""Deterministic mock mastery engine (Day-1 stand-in for Member 1's GlassKT).

TODO(member-1): replace with inference.GlassKTEngine (same interface).
"""
from shared.concepts import with_prerequisites
from shared.schemas import Interaction

CORRECT_GAIN = 0.15   # move 15% of the way to 1.0
WRONG_DROP = 0.13


class MockMasteryEngine:
    def update_and_diagnose(
        self, mastery: list[float], interaction: Interaction
    ) -> tuple[list[float], int]:
        new = list(mastery)
        c = interaction.concept_id
        if interaction.is_step_correct == 1:
            new[c] = new[c] + CORRECT_GAIN * (1.0 - new[c])
        elif interaction.is_step_correct == 0:
            new[c] = max(0.0, new[c] - WRONG_DROP)
        # -1 (cannot verify): mastery stays unchanged

        # Bottleneck: lowest mastery among the concept(s) and prerequisites up to 2 levels up.
        # Ties go to the earlier candidate, so the asked-about concept wins ties.
        candidates = with_prerequisites([c] + list(interaction.required_concept_ids), depth=2)
        bottleneck = min(candidates, key=lambda i: new[i])
        return new, bottleneck

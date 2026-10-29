"""Rule-based stand-in for GlassKTEngine with the same API (see CLAUDE.md)."""
from __future__ import annotations

import os

from .constants import COLD_START_MASTERY, HISTORY_LIMIT, N_CONCEPTS, PREREQ_DEPTH
from .qmatrix import QMatrix, load_qmatrix

_RIGHT_GAIN = 0.1
_WRONG_LOSS = 0.1


class MockGlassKTEngine:
    """Mastery is rebuilt from the history on every call, starting at 0.50.

    correct=1: m[c] += 0.1 * (1 - m[c]); correct=0: m[c] -= 0.1 * m[c]; -1: no change.
    The bottleneck is always the lowest-mastery candidate, so the source is
    "lowest_mastery" even after a wrong answer (the real engine uses "attribution").
    """

    def __init__(
        self,
        weights_path: str | os.PathLike | None = None,
        q_matrix_path: str | os.PathLike | None = None,
        device: str = "cpu",
    ):
        self.weights_path = weights_path  # unused by the mock
        self.device = device
        self.qmatrix: QMatrix = load_qmatrix(q_matrix_path)

    def update_and_diagnose(self, history: list[dict], new_interaction: dict) -> dict:
        _validate(new_interaction)
        verified = [_copy(h) for h in history if h.get("correct") in (0, 1)]
        out_history = verified
        if new_interaction["correct"] in (0, 1):
            out_history = verified + [_copy(new_interaction)]
        out_history = out_history[-HISTORY_LIMIT:]

        cold_start = len(verified) == 0
        # Mastery must be a pure function of the returned history, or a later -1
        # call (which returns that history unchanged) would move it. So the first
        # verified answer is stored but only shows up once a second one exists.
        mastery = [COLD_START_MASTERY] * N_CONCEPTS if len(out_history) <= 1 else _reconstruct(out_history)

        concept_id = new_interaction["concept_id"]
        candidates = self.candidates(new_interaction)
        if cold_start:
            bottleneck, source = concept_id, "cold_start"
        else:
            # min() keeps the first of equal values, so ties go to the asked concept.
            bottleneck, source = min(candidates, key=lambda c: mastery[c]), "lowest_mastery"

        return {
            "mastery_vector": [round(m, 4) for m in mastery],
            "bottleneck_concept_id": bottleneck,
            "bottleneck_source": source,
            "bottleneck_scores": {c: round(1.0 - mastery[c], 4) for c in candidates},
            "history": out_history,
        }

    def candidates(self, interaction: dict) -> list[int]:
        """concept_id, required concepts, then their prerequisites up to 2 levels.

        Order matters only for ties: the asked concept first, then required, then the rest.
        """
        seeds = list(dict.fromkeys([interaction["concept_id"], *interaction.get("required_concept_ids", [])]))
        prereqs = {p for c in seeds for p in self.qmatrix.prereqs_up_to(c, PREREQ_DEPTH)}
        return seeds + sorted(prereqs - set(seeds))


def _reconstruct(history: list[dict]) -> list[float]:
    mastery = [COLD_START_MASTERY] * N_CONCEPTS
    for step in history:
        c = step["concept_id"]
        if step["correct"] == 1:
            mastery[c] += _RIGHT_GAIN * (1.0 - mastery[c])
        elif step["correct"] == 0:
            mastery[c] -= _WRONG_LOSS * mastery[c]
    return mastery


def _copy(interaction: dict) -> dict:
    copied = dict(interaction)
    if "required_concept_ids" in copied:
        copied["required_concept_ids"] = list(copied["required_concept_ids"])
    return copied


def _validate(interaction: dict) -> None:
    ids = [interaction.get("concept_id"), *interaction.get("required_concept_ids", [])]
    if not all(isinstance(i, int) and 0 <= i < N_CONCEPTS for i in ids):
        raise ValueError(f"concept ids must be ints in 0..{N_CONCEPTS - 1}, got {ids}")
    if interaction.get("correct") not in (1, 0, -1):
        raise ValueError(f"correct must be 1, 0 or -1, got {interaction.get('correct')!r}")

"""Rule-based stand-in for GlassKTEngine with the same API (see CLAUDE.md)."""
from __future__ import annotations

import os

from .constants import COLD_START_MASTERY, COLD_START_STEPS, HISTORY_LIMIT, N_CONCEPTS, PREREQ_DEPTH
from .interactions import fill_steps_since_last
from .qmatrix import QMatrix, load_qmatrix

_RIGHT_GAIN = 0.1
_WRONG_LOSS = 0.1


class MockGlassKTEngine:
    """Mastery is rebuilt from the history on every call, starting at 0.50.

    The rule-based model: correct=1 -> m[c] += 0.1 * (1 - m[c]); correct=0 ->
    m[c] -= 0.1 * m[c]. It is blended with 0.50 by the cold-start weight
    w = min(1, n_verified / 5). The bottleneck is always the lowest-mastery
    candidate, so the source is "lowest_mastery" even after a wrong answer (the
    real engine uses "attribution" there).

    A correct == -1 call runs the same `_diagnose` on the unchanged history, so
    it cannot diverge from a recompute.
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
        # steps_since_last is optional; it is derived from the verified history when absent.
        verified, new = fill_steps_since_last([h for h in history if h.get("correct") in (0, 1)], new_interaction)
        if new["correct"] in (0, 1):
            verified.append(new)
        return self._diagnose(verified[-HISTORY_LIMIT:], new)

    def _diagnose(self, history: list[dict], interaction: dict) -> dict:
        """The one place output is computed. `history` is verified and already capped."""
        n_verified = len(history)
        w = min(1.0, n_verified / COLD_START_STEPS)
        model = _reconstruct(history)
        mastery = [round(COLD_START_MASTERY * (1 - w) + m * w, 4) for m in model]

        candidates = self.candidates(interaction)
        if n_verified == 0:
            bottleneck, source = interaction["concept_id"], "cold_start"
        else:
            # min() keeps the first of equal values, so ties go to the asked concept.
            bottleneck, source = min(candidates, key=lambda c: mastery[c]), "lowest_mastery"

        return {
            "mastery_vector": mastery,
            "bottleneck_concept_id": bottleneck,
            "bottleneck_source": source,
            "bottleneck_scores": {str(c): round(1.0 - mastery[c], 4) for c in candidates},
            "history": history,
        }

    def candidates(self, interaction: dict) -> list[int]:
        """concept_id, required concepts, then their prerequisites up to 2 levels.

        Order matters only for ties: the asked concept first, then required, then the rest.
        """
        seeds = list(dict.fromkeys([interaction["concept_id"], *interaction.get("required_concept_ids", [])]))
        prereqs = {p for c in seeds for p in self.qmatrix.prereqs_up_to(c, PREREQ_DEPTH)}
        return seeds + sorted(prereqs - set(seeds))


def apply_step(mastery: list[float], step: dict) -> None:
    """Apply one interaction to `mastery` in place. correct == -1 changes nothing."""
    c = step["concept_id"]
    if step["correct"] == 1:
        mastery[c] += _RIGHT_GAIN * (1.0 - mastery[c])
    elif step["correct"] == 0:
        mastery[c] -= _WRONG_LOSS * mastery[c]


def _reconstruct(history: list[dict]) -> list[float]:
    mastery = [COLD_START_MASTERY] * N_CONCEPTS
    for step in history:
        apply_step(mastery, step)
    return mastery


def _validate(interaction: dict) -> None:
    ids = [interaction.get("concept_id"), *interaction.get("required_concept_ids", [])]
    if not all(isinstance(i, int) and 0 <= i < N_CONCEPTS for i in ids):
        raise ValueError(f"concept ids must be ints in 0..{N_CONCEPTS - 1}, got {ids}")
    if interaction.get("correct") not in (1, 0, -1):
        raise ValueError(f"correct must be 1, 0 or -1, got {interaction.get('correct')!r}")
    gap = interaction.get("steps_since_last")
    if gap is not None and (not isinstance(gap, int) or gap < 0):
        raise ValueError(f"steps_since_last must be a non-negative int when given, got {gap!r}")

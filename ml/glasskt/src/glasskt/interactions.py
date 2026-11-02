"""Interaction helpers shared by every engine (mock now, the trained engine later)."""
from __future__ import annotations

from .constants import N_CONCEPTS


def copy_interaction(interaction: dict) -> dict:
    copied = dict(interaction)
    if "required_concept_ids" in copied:
        copied["required_concept_ids"] = list(copied["required_concept_ids"])
    return copied


def derive_steps_since_last(history: list[dict], concept_id: int) -> int:
    """Steps back to the last time `concept_id` appeared in `history`.

    1 means the previous step, 2 the one before, and so on. 0 means never seen.
    `history` must hold verified interactions only, oldest first.
    """
    for back, step in enumerate(reversed(history), start=1):
        if step["concept_id"] == concept_id:
            return back
    return 0


def fill_steps_since_last(verified: list[dict], new_interaction: dict) -> tuple[list[dict], dict]:
    """Copies of `verified` and `new_interaction` with `steps_since_last` filled in.

    The field is optional. A missing (or None) value is derived from the verified
    history before it; an explicit value is kept as given. History entries are
    filled in order, so each one sees only the entries before it.
    """
    filled: list[dict] = []
    for entry in verified:
        entry = copy_interaction(entry)
        if entry.get("steps_since_last") is None:
            entry["steps_since_last"] = derive_steps_since_last(filled, entry["concept_id"])
        filled.append(entry)
    new = copy_interaction(new_interaction)
    if new.get("steps_since_last") is None:
        new["steps_since_last"] = derive_steps_since_last(filled, new["concept_id"])
    return filled, new


def validate_interaction(interaction: dict) -> None:
    """Raise ValueError unless the ids, `correct` and (when given) `steps_since_last` are valid."""
    ids = [interaction.get("concept_id"), *interaction.get("required_concept_ids", [])]
    if not all(isinstance(i, int) and 0 <= i < N_CONCEPTS for i in ids):
        raise ValueError(f"concept ids must be ints in 0..{N_CONCEPTS - 1}, got {ids}")
    if interaction.get("correct") not in (1, 0, -1):
        raise ValueError(f"correct must be 1, 0 or -1, got {interaction.get('correct')!r}")
    gap = interaction.get("steps_since_last")
    if gap is not None and (not isinstance(gap, int) or gap < 0):
        raise ValueError(f"steps_since_last must be a non-negative int when given, got {gap!r}")


def concept_evidence(history: list[dict]) -> list[int]:
    """Verified attempts per concept in `history`: every required concept of a step is credited once
    (an empty required list means the step's own concept). `history` is verified interactions only."""
    counts = [0] * N_CONCEPTS
    for step in history:
        for c in set(step.get("required_concept_ids") or [step["concept_id"]]):
            counts[c] += 1
    return counts

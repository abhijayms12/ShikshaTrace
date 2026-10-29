"""Interaction helpers shared by every engine (mock now, the trained engine later)."""
from __future__ import annotations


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

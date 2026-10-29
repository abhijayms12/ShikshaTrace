import pytest

from glasskt.interactions import derive_steps_since_last, fill_steps_since_last
from ml.glasskt.inference import GlassKTEngine


def h(concept_id, gap=None, correct=1):
    entry = {"concept_id": concept_id, "required_concept_ids": [concept_id], "correct": correct, "difficulty": 0.0}
    if gap is not None:
        entry["steps_since_last"] = gap
    return entry


def test_derive():
    history = [h(1), h(2), h(3), h(2)]
    assert derive_steps_since_last(history, 2) == 1
    assert derive_steps_since_last(history, 3) == 2
    assert derive_steps_since_last(history, 1) == 4
    assert derive_steps_since_last(history, 9) == 0
    assert derive_steps_since_last([], 1) == 0


def test_fill_derives_history_in_order_and_keeps_explicit():
    history, new = fill_steps_since_last([h(1), h(2), h(1, gap=7), h(1)], h(2))
    assert [e["steps_since_last"] for e in history] == [0, 0, 7, 1]
    assert new["steps_since_last"] == 3


def test_fill_does_not_mutate_inputs():
    original = [h(1), h(1)]
    fill_steps_since_last(original, h(1))
    assert all("steps_since_last" not in e for e in original)


def test_inference_stub_derives_before_it_hits_the_todo():
    engine = object.__new__(GlassKTEngine)  # the constructor is still a stub
    with pytest.raises(NotImplementedError):  # not KeyError for the missing field
        engine.update_and_diagnose([], h(1))

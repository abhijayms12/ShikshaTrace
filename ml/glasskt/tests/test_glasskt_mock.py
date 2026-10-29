"""Legacy MockMasteryEngine adapter. Duck-typed inputs so this needs no pydantic."""
from types import SimpleNamespace

from ml.glasskt.mock import MockMasteryEngine


def _i(concept, step, required=None):
    return SimpleNamespace(concept_id=concept, required_concept_ids=required or [concept], is_step_correct=step)


def test_wrong_step_lowers_and_correct_raises():
    e = MockMasteryEngine()
    m = [0.5] * 15
    down, _ = e.update_and_diagnose(m, _i(12, 0))
    assert down[12] < 0.5
    up, _ = e.update_and_diagnose(m, _i(12, 1))
    assert up[12] > 0.5


def test_unverifiable_step_leaves_mastery_unchanged():
    m = [0.5] * 15
    new, _ = MockMasteryEngine().update_and_diagnose(m, _i(12, -1))
    assert new == m


def test_bottleneck_follows_prerequisites():
    m = [0.9] * 15
    m[6] = 0.19  # AP_NEG_FRAC_DIFF is a prerequisite of AP_FIND_N (8)
    _, bottleneck = MockMasteryEngine().update_and_diagnose(m, _i(8, -1))
    assert bottleneck == 6

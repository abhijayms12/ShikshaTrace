"""Causal bottleneck label and chapter-interleaved curriculum for glasskt.synth.

Placeholder Q-Matrix: 8 <- 7 <- 5,6 ; 9 <- 5,7 ; 2 <- 0,1 ; 1 <- 0 ; 13 <- 12 <- 14.
"""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import glasskt.synth as synth
from glasskt import load_qmatrix
from glasskt.synth import (
    CHAPTERS, Curriculum, SynthConfig, effective_mastery, generate, prereq_index, required_state,
)

# The hand-computed expectations below are for this graph, so pin it (not the repo's real Q-Matrix).
QM = load_qmatrix(Path(__file__).parent / "fixtures" / "q_matrix_placeholder.json")
INDEX = prereq_index(QM)


def high(**low):
    """Everyone at 0.9, except the given concepts, e.g. high(c8=0.1)."""
    t = [0.9] * 15
    for k, v in low.items():
        t[int(k.removeprefix("c"))] = v
    return t


def test_prereq_depths_use_the_shortest_level():
    assert QM.prereq_depths(8) == {7: 1, 5: 2, 6: 2}
    assert QM.prereq_depths(9) == {5: 1, 7: 1, 6: 2}
    assert QM.prereq_depths(2) == {0: 1, 1: 1}  # 0 is also reachable via 1, but level 1 wins
    assert QM.prereq_depths(13) == {12: 1, 14: 2}
    assert QM.prereq_depths(8, depth=1) == {7: 1}
    assert QM.prereq_depths(0) == {}


@pytest.mark.parametrize("true,concept,offset,expected", [
    (high(c8=0.1), 8, 0.0, (0.1, 8)),                 # its own mastery is the binding term
    (high(c6=0.2), 8, 0.0, (0.2, 6)),                 # one prerequisite lower: it binds
    (high(c7=0.2), 8, 0.0, (0.2, 7)),
    (high(c0=0.3), 0, 0.0, (0.3, 0)),                 # no prerequisites
    (high(c8=0.3, c7=0.3), 8, 0.0, (0.3, 7)),         # tie own vs prerequisite: the prerequisite
    (high(c7=0.3, c5=0.3), 8, 0.0, (0.3, 5)),         # tie across levels: the deeper one
    (high(c5=0.3, c6=0.3), 9, 0.0, (0.3, 6)),         # 5 is level 1, 6 is level 2: the deeper one
    (high(c5=0.2, c6=0.2), 8, 0.0, (0.2, 5)),         # same level: the lower id
    (high(c0=0.3, c1=0.3), 2, 0.0, (0.3, 0)),         # both level 1: the lower id
    (high(c8=0.6, c7=0.5), 8, 0.15, (0.6, 8)),        # offset: 0.5 + 0.15 = 0.65 is above 0.6, so own binds
    (high(c8=0.6, c7=0.5), 8, 0.0, (0.5, 7)),
    (high(c8=0.6, c7=0.5), 8, -0.1, (0.4, 7)),        # a negative offset pulls the cap below the prerequisite
])
def test_effective_mastery_and_binding_term(true, concept, offset, expected):
    eff, binding = effective_mastery(true, concept, INDEX, offset)
    assert eff == pytest.approx(expected[0]) and binding == expected[1]


def test_required_state_picks_the_lowest_effective_required_concept():
    # required [8, 6]: eff(8) is own 0.4, eff(6) is 0.9
    eff, label, _ = required_state(high(c8=0.4), [8, 6], INDEX, 0.0)
    assert (eff, label) == (pytest.approx(0.4), 8)
    # the binding prerequisite of the lowest required concept is the label
    eff, label, mean = required_state(high(c6=0.3), [7, 6], INDEX, 0.0)
    assert (eff, label) == (pytest.approx(0.3), 6)
    assert mean == pytest.approx(0.3)
    # ties between required concepts go to the first (the asked concept)
    eff, label, _ = required_state(high(c6=0.2), [8, 7], INDEX, 0.0)
    assert (eff, label) == (pytest.approx(0.2), 6)
    # the later required concept binds when it is lower
    eff, label, mean = required_state(high(c2=0.5, c1=0.2), [2, 3], INDEX, 0.0)
    assert (eff, label) == (pytest.approx(0.2), 1)
    assert mean == pytest.approx((0.2 + 0.9) / 2)


def test_label_on_generated_wrong_answers_matches_the_definition():
    """With learning and forgetting off, the logged state is the answer-time state."""
    frozen = replace(SynthConfig(), lr_correct=0.0, lr_wrong=0.0, forget=1.0)
    res = generate(25, 5, QM, frozen)
    wrong = [r for r in res.rows if r["correct"] == 0]
    assert wrong
    for r in wrong:
        _, label, _ = required_state(r["true_mastery"], r["required_concept_ids"], INDEX, 0.0)
        assert r["true_bottleneck"] == label


def test_p_correct_label_and_curriculum_share_one_eff_function(monkeypatch):
    """Patch the single effective-mastery function: P(correct) and the label both follow it."""
    calls = []

    def stub(true, concept, index, offset):
        calls.append(concept)
        return 0.25, (concept + 1) % 15

    monkeypatch.setattr(synth, "effective_mastery", stub)
    res = generate(8, 9, QM)
    assert calls
    cfg = SynthConfig()
    for i, r in enumerate(res.rows):
        expected_p = cfg.floor + cfg.span / (1 + np.exp(-(cfg.slope * (0.25 - 0.5) - r["difficulty_true"])))
        assert res.p_correct[i] == pytest.approx(expected_p, abs=1e-5)  # difficulty is stored rounded
        assert res.mean_eff_required[i] == 0.25
        if r["correct"] == 0:
            assert r["true_bottleneck"] == (r["concept_id"] + 1) % 15  # first required concept's binding term


def test_default_offset_is_zero():
    assert SynthConfig().prereq_offset == 0.0


# ---- chapter-interleaved curriculum ----------------------------------------------------------------

def test_chapters_cover_all_concepts_in_order():
    assert [c for chapter in CHAPTERS for c in chapter] == list(range(15))


def test_curriculum_starts_each_chapter_at_its_first_concept():
    cur = Curriculum(gate=0.7, max_attempts=12)
    assert [cur.current(i) for i in range(3)] == [0, 5, 10]


def test_curriculum_advances_on_mastery():
    cur = Curriculum(gate=0.7, max_attempts=12)
    cur.advance(lambda c: 0.69)
    assert [cur.current(i) for i in range(3)] == [0, 5, 10]
    cur.advance(lambda c: 0.7 if c in (0, 1) else 0.1)  # chapter 0 chains through 0 and 1, the others stay
    assert [cur.current(i) for i in range(3)] == [2, 5, 10]


def test_curriculum_advances_after_12_attempts_not_before():
    cur = Curriculum(gate=0.7, max_attempts=12)
    for _ in range(11):
        cur.record_attempt(5)
    cur.advance(lambda c: 0.0)
    assert cur.current(1) == 5
    cur.record_attempt(5)
    cur.advance(lambda c: 0.0)
    assert [cur.current(i) for i in range(3)] == [0, 6, 10]


def test_curriculum_stops_at_the_last_concept_of_a_chapter():
    cur = Curriculum(gate=0.7, max_attempts=12)
    cur.advance(lambda c: 1.0)
    assert [cur.current(i) for i in range(3)] == [4, 9, 14]
    for _ in range(50):
        cur.record_attempt(4)
    cur.advance(lambda c: 1.0)
    assert cur.current(0) == 4


def test_every_student_interleaves_chapters():
    res = generate(50, 42, QM)
    chapter_of = {c: i for i, chapter in enumerate(CHAPTERS) for c in chapter}
    rows_by = {}
    for r in res.rows:
        rows_by.setdefault(r["student_id"], []).append(r)
    full = sum(len({chapter_of[r["concept_id"]] for r in rows[:30]}) == 3 for rows in rows_by.values())
    assert full >= 0.9 * 50

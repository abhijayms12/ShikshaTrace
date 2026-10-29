"""Contract every GlassKT engine class must pass. Add real engines to ENGINE_CLASSES."""
import copy
import json
import random

import pytest

from glasskt import MockGlassKTEngine, load_qmatrix

ENGINE_CLASSES = [MockGlassKTEngine]
SOURCES = {"attribution", "lowest_mastery", "cold_start"}
QM = load_qmatrix()


@pytest.fixture(params=ENGINE_CLASSES, ids=lambda c: c.__name__)
def engine(request):
    return request.param()


def step(concept_id, correct, required=None, difficulty=0.0, gap=1):
    return {
        "concept_id": concept_id,
        "required_concept_ids": [concept_id] if required is None else required,
        "correct": correct,
        "difficulty": difficulty,
        "steps_since_last": gap,
    }


def candidates(interaction):
    seeds = {interaction["concept_id"], *interaction["required_concept_ids"]}
    found = set(seeds)
    for c in seeds:
        found.update(QM.prereqs_up_to(c, 2))
    return found


def run(engine, steps):
    """Feed steps one by one, passing back the returned history. Returns the last result."""
    history, result = [], None
    for s in steps:
        result = engine.update_and_diagnose(history, s)
        history = result["history"]
    return result


def random_steps(n, seed=42):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        c = rng.randrange(15)
        req = rng.sample(range(15), rng.randint(1, 3))
        out.append(step(c, rng.choice([1, 0, -1]), req, rng.uniform(-1, 1), rng.randint(0, 5)))
    return out


def check_shape(result):
    assert set(result) == {
        "mastery_vector", "bottleneck_concept_id", "bottleneck_source", "bottleneck_scores", "history",
    }
    mv = result["mastery_vector"]
    assert len(mv) == 15
    assert all(type(m) is float and 0.0 <= m <= 1.0 and round(m, 4) == m for m in mv)
    assert type(result["bottleneck_concept_id"]) is int
    assert 0 <= result["bottleneck_concept_id"] < 15
    assert result["bottleneck_source"] in SOURCES
    scores = result["bottleneck_scores"]
    assert all(type(k) is int and isinstance(v, float) for k, v in scores.items())
    assert result["bottleneck_concept_id"] in scores
    assert len(result["history"]) <= 50
    assert all(h["correct"] in (0, 1) for h in result["history"])
    json.dumps(result)  # Member 4 serialises this into Redis


def test_shape_and_ranges(engine):
    for s in random_steps(120):  # each one as a cold start
        check_shape(engine.update_and_diagnose([], s))
    check_shape(run(engine, random_steps(120)))  # and as one long session


def test_constructor_signature(engine):
    cls = type(engine)
    cls(weights_path=None, q_matrix_path=None, device="cpu")


@pytest.mark.parametrize("correct", [1, 0])
def test_unverifiable_leaves_mastery_and_history_unchanged(engine, correct):
    base = run(engine, [step(7, correct), step(5, 1), step(7, 0), step(8, 1, [8, 7])])
    before = copy.deepcopy(base)
    result = engine.update_and_diagnose(base["history"], step(8, -1, [8, 7]))
    check_shape(result)
    assert result["mastery_vector"] == before["mastery_vector"]
    assert result["history"] == before["history"]
    assert base == before  # input not mutated
    assert result["bottleneck_source"] != "attribution"
    cand = candidates(step(8, -1, [8, 7]))
    assert result["bottleneck_concept_id"] in cand
    lowest = min(result["mastery_vector"][c] for c in cand)
    assert result["mastery_vector"][result["bottleneck_concept_id"]] == lowest


@pytest.mark.parametrize("first", [1, 0])
def test_unverifiable_right_after_cold_start_changes_nothing(engine, first):
    """Mastery must be a function of the returned history, or -1 would move it."""
    s1 = engine.update_and_diagnose([], step(0, first))
    s2 = engine.update_and_diagnose(s1["history"], step(0, -1))
    assert s2["mastery_vector"] == s1["mastery_vector"]
    assert s2["history"] == s1["history"]
    s3 = engine.update_and_diagnose(s2["history"], step(0, -1))
    assert s3["mastery_vector"] == s1["mastery_vector"]


def test_cold_start(engine):
    for correct in (1, 0, -1):
        s = step(9, correct, [9, 7])
        result = engine.update_and_diagnose([], s)
        check_shape(result)
        assert result["mastery_vector"] == [0.5] * 15
        assert result["bottleneck_source"] == "cold_start"
        assert result["bottleneck_concept_id"] == 9
        assert len(result["history"]) == (0 if correct == -1 else 1)


def test_correct_answer_uses_lowest_mastery_candidate(engine):
    result = run(engine, [step(5, 0), step(5, 0), step(7, 1, [7, 5])])
    cand = candidates(step(7, 1, [7, 5]))
    assert result["bottleneck_source"] == "lowest_mastery"
    assert result["bottleneck_concept_id"] in cand
    lowest = min(result["mastery_vector"][c] for c in cand)
    assert result["mastery_vector"][result["bottleneck_concept_id"]] == lowest


def test_wrong_answer_bottleneck_is_a_candidate(engine):
    result = run(engine, [step(5, 0), step(8, 1), step(8, 0, [8])])
    assert result["bottleneck_source"] in {"attribution", "lowest_mastery"}
    assert result["bottleneck_concept_id"] in candidates(step(8, 0, [8]))


def test_bottleneck_always_in_candidates(engine):
    rng_steps = random_steps(200, seed=7)
    history = []
    for s in rng_steps:
        result = engine.update_and_diagnose(history, s)
        history = result["history"]
        cand = candidates(s)
        assert result["bottleneck_concept_id"] in cand
        assert set(result["bottleneck_scores"]) <= cand


def test_history_capped_at_50_and_keeps_latest(engine):
    steps = [step(i % 15, 1 if i % 3 else 0, gap=i) for i in range(60)]
    result = run(engine, steps)
    assert len(result["history"]) == 50
    assert [h["steps_since_last"] for h in result["history"]] == list(range(10, 60))


def test_mastery_moves_in_the_right_direction(engine):
    up = run(engine, [step(0, 1), step(0, 1)])
    down = run(engine, [step(0, 0), step(0, 0)])
    assert up["mastery_vector"][0] > 0.5 > down["mastery_vector"][0]


def test_input_history_not_mutated(engine):
    history = run(engine, random_steps(30, seed=3))["history"]
    snapshot = copy.deepcopy(history)
    engine.update_and_diagnose(history, step(2, 0, [2, 1]))
    assert history == snapshot

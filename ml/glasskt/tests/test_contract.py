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
    assert all(type(k) is str and isinstance(v, float) for k, v in scores.items())  # JSON-safe keys
    assert str(result["bottleneck_concept_id"]) in scores
    assert len(result["history"]) <= 50
    assert all(h["correct"] in (0, 1) for h in result["history"])
    assert json.loads(json.dumps(result)) == result  # Member 4 round-trips this through Redis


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


def test_unverifiable_equals_recompute_on_same_history(engine):
    """(a) A -1 call returns what computing on the unchanged history gives."""
    history = []
    for s in random_steps(80, seed=11):
        result = engine.update_and_diagnose(history, s)
        history = result["history"]
        probe = step(s["concept_id"], -1, s["required_concept_ids"])
        again = engine.update_and_diagnose(history, probe)
        assert again["mastery_vector"] == result["mastery_vector"]
        assert again["history"] == result["history"]
        assert again == engine.update_and_diagnose(history, probe)  # deterministic
        if s["correct"] == 1 and result["bottleneck_source"] != "cold_start":
            assert again == result  # a right answer also uses the lowest-mastery candidate


@pytest.mark.parametrize("correct,direction", [(1, 1), (0, -1)])
def test_one_verified_answer_moves_mastery(engine, correct, direction):
    """(b) The first verified answer counts immediately."""
    result = engine.update_and_diagnose([], step(0, correct))
    check_shape(result)
    assert (result["mastery_vector"][0] - 0.5) * direction > 0
    assert result["mastery_vector"][1:] == [0.5] * 14
    assert result["bottleneck_source"] != "cold_start"
    assert len(result["history"]) == 1


def test_unverifiable_on_empty_history_is_cold_start(engine):
    """(c) No verified answers: all 0.50, cold_start, bottleneck is concept_id."""
    result = engine.update_and_diagnose([], step(9, -1, [9, 7]))
    check_shape(result)
    assert result["mastery_vector"] == [0.5] * 15
    assert result["bottleneck_source"] == "cold_start"
    assert result["bottleneck_concept_id"] == 9
    assert result["history"] == []


def test_cold_start_blend_weight(engine):
    """final = 0.5 * (1 - w) + model * w with w = min(1, n_verified / 5)."""
    history = []
    for n in range(1, 8):
        result = engine.update_and_diagnose(history, step(3, 1))
        history = result["history"]
        w = min(1.0, n / 5)
        model = 1 - 0.5 * 0.9**n  # n right answers: gap to 1.0 shrinks by 0.9 each time
        assert result["mastery_vector"][3] == round(0.5 * (1 - w) + model * w, 4)


def test_output_survives_json_round_trip(engine):
    history = []
    for s in random_steps(60, seed=5):
        result = engine.update_and_diagnose(history, s)
        assert json.loads(json.dumps(result)) == result
        history = json.loads(json.dumps(result["history"]))  # as stored in Redis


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
        assert {int(k) for k in result["bottleneck_scores"]} <= cand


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

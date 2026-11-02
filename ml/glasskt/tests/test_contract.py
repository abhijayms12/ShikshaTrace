"""Contract every GlassKT engine class must pass. Add real engines to ENGINE_CLASSES."""
import copy
import json
import random

import pytest

from glasskt import GlassKTEngine, MockGlassKTEngine, load_qmatrix

ENGINE_CLASSES = [MockGlassKTEngine, GlassKTEngine]
SOURCES = {"attribution", "lowest_mastery", "cold_start"}
QM = load_qmatrix()


@pytest.fixture(params=ENGINE_CLASSES, ids=lambda c: c.__name__)
def engine(request):
    return request.param()


def step(concept_id, correct, required=None, difficulty=0.0, gap=1):
    """gap=None leaves steps_since_last out, which the contract allows."""
    s = {
        "concept_id": concept_id,
        "required_concept_ids": [concept_id] if required is None else required,
        "correct": correct,
        "difficulty": difficulty,
    }
    if gap is not None:
        s["steps_since_last"] = gap
    return s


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


def recount_evidence(history):
    """Independent statement of the rule: each required concept of a verified step is one attempt."""
    counts = [0] * 15
    for h in history:
        for c in set(h["required_concept_ids"]):
            counts[c] += 1
    return counts


def check_shape(result):
    assert set(result) == {
        "mastery_vector", "bottleneck_concept_id", "bottleneck_source", "bottleneck_scores", "concept_evidence", "history",
    }
    ev = result["concept_evidence"]
    assert len(ev) == 15 and all(type(n) is int and n >= 0 for n in ev)
    assert ev == recount_evidence(result["history"])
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
    assert all(type(h["steps_since_last"]) is int and h["steps_since_last"] >= 0 for h in result["history"])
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
    # gap=None: a first-ever step has steps_since_last 0 (the default gap=1 would be inconsistent here)
    result = engine.update_and_diagnose([], step(0, correct, gap=None))
    check_shape(result)
    assert (result["mastery_vector"][0] - 0.5) * direction > 0
    assert result["mastery_vector"] != [0.5] * 15  # counts immediately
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
    """final = 0.5 * (1 - w) + model * w with w = min(1, n_verified / 5), where `model` is the
    engine's own mastery (`model_mastery`) on the same verified history."""
    history = []
    for n in range(1, 8):
        result = engine.update_and_diagnose(history, step(3, 1, difficulty=0.2 * n % 1))
        history = result["history"]
        w = min(1.0, n / 5)
        model = engine.model_mastery(history)
        assert len(model) == 15
        assert result["mastery_vector"] == [round(0.5 * (1 - w) + m * w, 4) for m in model]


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


def test_concept_evidence_counts_verified_attempts(engine):
    out = run(engine, [step(5, 1), step(6, 0, [6, 5]), step(7, -1, [7]), step(5, 0), step(8, 1, [8, 7, 8])])
    assert out["concept_evidence"][5] == 3                  # steps 1, 2 (as a required concept) and 4
    assert out["concept_evidence"][6] == 1
    assert out["concept_evidence"][7] == 1                  # only the verified step 5 counts; the -1 step does not
    assert out["concept_evidence"][8] == 1                  # a repeated id in one step is one attempt
    assert sum(out["concept_evidence"]) == 3 + 1 + 1 + 1
    assert engine.update_and_diagnose([], step(9, -1, [9]))["concept_evidence"] == [0] * 15   # cold start


def test_concept_evidence_follows_the_history_window_and_unverifiable_calls(engine):
    steps = [step(i % 15, 1, gap=1) for i in range(70)]
    out = run(engine, steps)
    assert sum(out["concept_evidence"]) == 50               # only the last 50 verified steps are in the history
    probe = engine.update_and_diagnose(out["history"], step(3, -1, [3]))
    assert probe["concept_evidence"] == out["concept_evidence"]   # a -1 call leaves the evidence unchanged


def test_scores_cover_every_candidate_exactly(engine):
    """bottleneck_scores has one entry per candidate: concept_id, required concepts, prerequisites to depth 2."""
    history = []
    for s in random_steps(80, seed=17):
        result = engine.update_and_diagnose(history, s)
        history = result["history"]
        assert {int(k) for k in result["bottleneck_scores"]} == candidates(s)


def test_wrong_answer_bottleneck_is_the_asked_concept_or_a_weaker_candidate(engine):
    """Whatever the attribution rule, it never blames a candidate that is stronger than the asked concept."""
    history = []
    for s in random_steps(120, seed=29):
        result = engine.update_and_diagnose(history, s)
        history = result["history"]
        if s["correct"] == 0 and result["bottleneck_source"] == "attribution":
            m, b = result["mastery_vector"], result["bottleneck_concept_id"]
            assert b == s["concept_id"] or m[b] <= m[s["concept_id"]]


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
    up = run(engine, [step(0, 1, gap=None), step(0, 1, gap=None)])  # derived gaps: 0, then 1
    down = run(engine, [step(0, 0, gap=None), step(0, 0, gap=None)])
    assert up["mastery_vector"][0] > 0.5 > down["mastery_vector"][0]


def explicit_gap(verified_so_far, concept_id):
    """Independent statement of the rule: steps back to the concept's last appearance, 0 if never."""
    for back, h in enumerate(reversed(verified_so_far), start=1):
        if h["concept_id"] == concept_id:
            return back
    return 0


def test_derived_steps_since_last_matches_explicit(engine):
    """A missing steps_since_last gives exactly the output an explicit, correct value gives."""
    derived_history, explicit_history, verified = [], [], []
    for s in random_steps(150, seed=21):
        with_gap = {**s, "steps_since_last": explicit_gap(verified, s["concept_id"])}
        without_gap = {k: v for k, v in s.items() if k != "steps_since_last"}
        derived = engine.update_and_diagnose(derived_history, without_gap)
        explicit = engine.update_and_diagnose(explicit_history, with_gap)
        assert derived == explicit
        derived_history, explicit_history = derived["history"], explicit["history"]
        if s["correct"] in (0, 1):
            verified = verified[-49:] + [with_gap]
        assert [h["steps_since_last"] for h in derived_history] == [h["steps_since_last"] for h in explicit_history]


def test_missing_steps_since_last_values(engine):
    first = engine.update_and_diagnose([], step(5, 1, gap=None))
    assert first["history"][-1]["steps_since_last"] == 0  # never seen
    history = first["history"]
    for c in (6, 7):
        history = engine.update_and_diagnose(history, step(c, 0, gap=None))["history"]
    assert [h["steps_since_last"] for h in history] == [0, 0, 0]
    again = engine.update_and_diagnose(history, step(5, 1, gap=None))["history"]
    assert again[-1]["steps_since_last"] == 3  # 5 was three steps back
    adjacent = engine.update_and_diagnose(again, step(5, 1, gap=None))["history"]
    assert adjacent[-1]["steps_since_last"] == 1
    # an unverifiable step with the field missing works and is not stored
    skipped = engine.update_and_diagnose(adjacent, step(5, -1, gap=None))
    assert skipped["history"] == adjacent


def test_explicit_steps_since_last_is_kept(engine):
    history = engine.update_and_diagnose([], step(5, 1, gap=9))["history"]
    assert history[-1]["steps_since_last"] == 9


@pytest.mark.parametrize("bad", [-1, 1.5, "2"])
def test_invalid_steps_since_last_rejected(engine, bad):
    with pytest.raises(ValueError):
        engine.update_and_diagnose([], step(5, 1, gap=bad))


def test_input_history_not_mutated(engine):
    history = run(engine, random_steps(30, seed=3))["history"]
    snapshot = copy.deepcopy(history)
    engine.update_and_diagnose(history, step(2, 0, [2, 1]))
    assert history == snapshot

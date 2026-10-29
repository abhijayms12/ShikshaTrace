"""SimStudent: deterministic, and the same dynamics as the batch generator."""
import numpy as np
import pytest

from glasskt import synth
from glasskt.qmatrix import load_qmatrix
from glasskt.synth import GROUPS, SimStudent, SynthConfig

QM = load_qmatrix()


def sequence(n=60, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        c = int(rng.integers(15))
        req = [c] + ([int(rng.integers(15))] if rng.random() < 0.3 else [])
        out.append((c, req, float(rng.uniform(-1, 1))))
    return out


def run(student, steps):
    return [student.step(c, req, d) for c, req, d in steps]


def test_same_seed_same_sequence_same_outcomes():
    steps = sequence()
    a, b = SimStudent(7, qmatrix=QM), SimStudent(7, qmatrix=QM)
    assert run(a, steps) == run(b, steps)
    assert a.true_mastery() == b.true_mastery()
    assert a.group == b.group


def test_reset_replays_the_same_student():
    steps = sequence()
    s = SimStudent(7, qmatrix=QM)
    first = run(s, steps)
    end = s.true_mastery()
    s.reset()
    assert s.n_steps == 0
    assert run(s, steps) == first
    assert s.true_mastery() == end


def test_different_seeds_differ_and_reset_can_reseed():
    steps = sequence()
    outcomes = {tuple(run(SimStudent(seed, qmatrix=QM), steps)) for seed in range(6)}
    assert len(outcomes) > 1
    s = SimStudent(1, qmatrix=QM)
    s.reset(seed=2)
    assert run(s, steps) == run(SimStudent(2, qmatrix=QM), steps)


def test_groups():
    assert SimStudent(1, group="low", qmatrix=QM).group == "low"
    assert SimStudent(1, group="high", qmatrix=QM).group == "high"
    drawn = {SimStudent(seed, qmatrix=QM).group for seed in range(30)}
    assert drawn == set(GROUPS)
    low = np.mean([np.mean(SimStudent(s, group="low", qmatrix=QM).true_mastery()) for s in range(60)])
    high = np.mean([np.mean(SimStudent(s, group="high", qmatrix=QM).true_mastery()) for s in range(60)])
    assert low < 0.4 < 0.6 < high  # Beta(2,5) mean 0.29, Beta(5,2) mean 0.71
    with pytest.raises(ValueError):
        SimStudent(1, group="medium", qmatrix=QM)


def test_replaying_a_batch_student_gives_the_same_dynamics():
    """Force the batch student's logged outcomes through SimStudent: the latent state and P(correct)
    must match the batch generator row by row. That is only possible if both use the same functions."""
    cfg, seed = SynthConfig(), 42
    for sid in (0, 1, 2):
        group = synth.assign_groups(10, seed)[sid]
        rows, p_batch, _ = synth._simulate_student(sid, group, seed, QM, cfg)

        sim = SimStudent(0, group=group, qmatrix=QM, config=cfg)
        a, b = cfg.beta_low if group == GROUPS[0] else cfg.beta_high
        sim._true = np.random.default_rng([seed, 1, sid]).beta(a, b, size=15)  # the batch student's start

        seen = []
        original = synth.p_correct_fn
        synth.p_correct_fn = lambda m, d, c: seen.append(original(m, d, c)) or seen[-1]
        try:
            class Forced:  # random() < p is right iff the value is 0.0
                value = 0.0
                def random(self):
                    return self.value
            sim._rng = forced = Forced()
            checked = 0
            for row, p in zip(rows, p_batch):
                if row["correct"] == -1:
                    continue  # the batch generator leaves the latent state alone on these rows
                forced.value = 0.0 if row["correct"] == 1 else 1.0
                got = sim.step(row["concept_id"], row["required_concept_ids"], row["difficulty_true"])
                assert got == row["correct"]
                assert seen[-1] == pytest.approx(p, abs=1e-6)
                assert sim.true_mastery() == pytest.approx(row["true_mastery"], abs=1e-6)  # logged after the step
                checked += 1
        finally:
            synth.p_correct_fn = original
        assert checked > 20


def test_batch_and_sim_call_the_same_functions(monkeypatch):
    calls = {"apply_outcome": 0, "p_correct_fn": 0, "required_state": 0}
    for name in calls:
        original = getattr(synth, name)

        def counted(*a, _n=name, _f=original, **k):
            calls[_n] += 1
            return _f(*a, **k)

        monkeypatch.setattr(synth, name, counted)

    synth._simulate_student(0, "low", 42, QM, SynthConfig())
    batch = dict(calls)
    assert all(v > 0 for v in batch.values())

    for name in calls:
        calls[name] = 0
    run(SimStudent(0, qmatrix=QM), sequence(10))
    assert calls == {"apply_outcome": 10, "p_correct_fn": 10, "required_state": 10}


def test_effective_mastery_is_capped_by_prerequisites():
    s = SimStudent(3, group="high", qmatrix=QM)
    s._true = np.full(15, 0.9)
    s._true[6] = 0.2                       # AP_NEG_FRAC_DIFF, prerequisite of 7 and 8
    assert s.effective_mastery(7) == pytest.approx(0.2)
    assert s.effective_mastery(8) == pytest.approx(0.2)   # depth 2 through 7
    assert s.effective_mastery(11) == pytest.approx(0.9)
    assert s.true_bottleneck([8]) == 6
    assert s.true_bottleneck([11]) == 10   # equal mastery: ties go to the prerequisite
    assert s.true_bottleneck([10]) == 10
    allv = s.effective_mastery()
    assert len(allv) == 15 and all(e <= t + 1e-12 for e, t in zip(allv, s.true_mastery()))
    assert allv[8] == s.effective_mastery(8)


def test_learning_and_forgetting_directions():
    s = SimStudent(5, group="low", qmatrix=QM)
    before = s.true_mastery()
    s.step(2, [2], 0.0)
    after = s.true_mastery()
    assert after[2] > before[2]                                      # practised: learns
    assert all(a < b for i, (a, b) in enumerate(zip(after, before)) if i != 2)   # others forget a little


def test_true_mastery_is_a_copy_and_inputs_are_validated():
    s = SimStudent(5, qmatrix=QM)
    s.true_mastery()[0] = 99.0
    assert s.true_mastery()[0] != 99.0
    with pytest.raises(ValueError):
        s.step(15, [15], 0.0)
    with pytest.raises(ValueError):
        s.step(3, [3, -1], 0.0)
    assert s.step(3, None, 0.0) in (0, 1)  # required defaults to [concept_id]

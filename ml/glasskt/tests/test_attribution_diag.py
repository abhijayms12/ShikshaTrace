"""eval/attribution_diag.py: estimators, ranking, strata, noise floor, and one small end-to-end run."""
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from glasskt import GlassKTEngine
from glasskt.inference import DEFAULT_WEIGHTS
from glasskt.synth import generate, write_csv, write_folds

EVAL = Path(__file__).resolve().parents[1] / "eval"
sys.path.insert(0, str(EVAL))
spec = importlib.util.spec_from_file_location("attribution_diag", EVAL / "attribution_diag.py")
diag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diag)


def event(asked, truth, cands, true_before, mastery=None, **extra):
    return {"asked": asked, "truth": truth, "candidates": cands, "n_candidates": len(cands), "student": 0, "group": "low",
            "chapter": 0, "in_window": True, "seen_before": True, "mastery": mastery if mastery is not None else list(true_before),
            "true_before": np.array(true_before), "true_after": np.array(true_before), **extra}


def test_bkt_update_matches_hand_computation():
    # known 0.3, slip 0.1, guess 0.2. right: post = .3*.9 / (.3*.9 + .7*.2) = .27/.41; then + (1 - post) * .1
    post = 0.27 / 0.41
    assert diag.bkt_update(0.3, True) == pytest.approx(post + (1 - post) * 0.1)
    # wrong: post = .3*.1 / (.3*.1 + .7*.8) = .03/.59
    post = 0.03 / 0.59
    assert diag.bkt_update(0.3, False) == pytest.approx(post + (1 - post) * 0.1)
    assert diag.bkt_update(0.3, True) > diag.bkt_update(0.3, False)
    p = 0.3
    for _ in range(30):
        p = diag.bkt_update(p, True)
    assert p > 0.95                                         # keeps rising on right answers


def test_laplace_accuracy():
    assert diag.laplace_accuracy(0, 0) == 0.5
    assert diag.laplace_accuracy(3, 4) == pytest.approx(4 / 6)
    assert diag.laplace_accuracy(0, 3) == pytest.approx(1 / 5)


def test_spearman_rows_and_summary():
    pred = np.array([[1.0, 2, 3, 4], [4.0, 3, 2, 1], [1.0, 1, 1, 1]])
    true = np.array([[10.0, 20, 30, 40]] * 3)
    rho = diag.spearman_rows(pred, true)
    assert rho[0] == pytest.approx(1.0) and rho[1] == pytest.approx(-1.0) and np.isnan(rho[2])  # constant row is undefined
    tied = diag.spearman_rows(np.array([[1.0, 1, 2, 3]]), np.array([[1.0, 2, 3, 4]]))[0]
    assert tied == pytest.approx(0.9486833, abs=1e-6)                                            # average ranks for ties
    s = diag.ranking_summary(np.array([0, 0, 1]), pred, true)
    assert s["n_undefined"] == 1
    assert s["n_students"] == 1                                                # student 1 has only the undefined row, so it is dropped
    assert s["student_mean"] == pytest.approx(0.0)                             # student 0: mean(1, -1)


def test_within_student_mean_is_taken_per_student_first():
    pred = np.array([[1.0, 2, 3], [3.0, 2, 1], [1.0, 2, 3]])
    true = np.array([[1.0, 2, 3]] * 3)
    s = diag.ranking_summary(np.array([0, 0, 1]), pred, true)
    assert s["student_mean"] == pytest.approx(np.mean([0.0, 1.0]))         # student 0: (1 + -1) / 2, student 1: 1
    assert s["row_mean"] == pytest.approx(1 / 3)
    assert s["student_median"] == pytest.approx(0.5)


def test_stratum_row_and_random_baseline():
    m = [0.5] * 15
    right = event(4, 0, [4, 0, 3], [0.2 if c == 0 else 0.6 for c in range(15)])            # margin finds 0
    wrong = event(4, 3, [4, 0, 3], [0.2 if c == 0 else 0.6 for c in range(15)])             # margin finds 0, truth is 3
    asked = event(4, 4, [4, 0, 3], m)
    row = diag.stratum_row("x", [right, wrong, asked])
    assert row["n_events"] == 3 and row["n_true_prereq"] == 2
    assert row["margin_exact"] == pytest.approx(0.5) and row["margin_recall"] == pytest.approx(1.0)
    assert row["random_exact"] == pytest.approx(1 / 3) and row["random_recall"] == pytest.approx(2 / 3)
    empty = diag.stratum_row("none", [asked])
    assert empty["n_true_prereq"] == 0 and empty["margin_exact"] is None


def test_strata_partition_the_events():
    evs = [event(4, 4, [4, 0, 3], [0.5] * 15), event(4, 0, [4, 0, 3], [0.5] * 15, in_window=False, seen_before=False),
           event(0, 0, [0], [0.5] * 15, group="high", chapter=1), event(4, 3, [4, 0], [0.5] * 15, in_window=False)]
    groups = diag.strata(evs)
    window = groups["(a) window (true-prerequisite events only)"]
    assert sum(len(v) for v in window.values()) == 2          # only the two true-prerequisite events
    assert [len(v) for v in window.values()] == [0, 1, 1]     # in window, outside but seen earlier, never seen
    for key in ("(b) group", "(c) number of candidates", "(d) chapter of the asked concept"):
        assert sum(len(v) for v in groups[key].values()) == len(evs)           # every event lands in exactly one stratum
    cands = groups["(c) number of candidates"]
    assert len(cands["1 candidate"]) == 1 and len(cands["2 candidates"]) == 1 and len(cands["3+ candidates"]) == 2


def test_noise_floor_is_the_oracle_at_zero_and_falls_with_sigma():
    rng = np.random.default_rng(0)
    evs = []
    for _ in range(300):
        t = rng.uniform(0.1, 0.9, 15)
        asked, p = 4, 3                                    # prerequisite 3 is the weaker one in half the events
        t[4], t[3] = (0.7, 0.3) if rng.random() < 0.5 else (0.3, 0.7)
        t[0] = 0.95                                        # the third candidate is never the weakest
        evs.append(event(asked, p if t[3] < t[4] else asked, [4, 0, 3], t))
    rows = diag.noise_rows(evs, draws=5, sigmas=(0.0, 0.3, 1.0))
    assert rows[0]["top1"] == 1.0                              # sigma 0 uses the true state
    assert rows[0]["top1"] > rows[1]["top1"] > rows[2]["top1"]
    assert diag.equivalent_sigma(rows, "top1", rows[1]["top1"]) == pytest.approx(0.3)
    assert diag.equivalent_sigma(rows, "top1", 0.0) is None    # below the whole curve


def test_level_rmse_and_rmse():
    e = event(0, 0, [0], [0.0, 1.0] + [0.5] * 13)
    assert diag.level_rmse([e]) == pytest.approx(np.sqrt(np.mean((np.array(e["true_before"]) - 0.5) ** 2)))
    assert diag.rmse([{"mastery": [0.5, 0.5], "true_before": np.array([0.4, 0.6])}], "mastery", "true_before") == pytest.approx(0.1)


def test_end_to_end_small_run(tmp_path):
    result = generate(60, 42)
    write_csv(result.rows, tmp_path / "synth.csv")
    write_folds(result.groups, 42, tmp_path / "folds.json")
    art = tmp_path / "artifacts"
    art.mkdir()
    shutil.copy(DEFAULT_WEIGHTS, art / "glasskt_weights.pt")
    shutil.copy(DEFAULT_WEIGHTS.with_name("config.json"), art / "config.json")
    variant = tmp_path / "w200"
    variant.mkdir()
    shutil.copy(DEFAULT_WEIGHTS, variant / "glasskt_weights.pt")              # stand-in for the retrained variant
    shutil.copy(DEFAULT_WEIGHTS.with_name("config.json"), variant / "config.json")
    conclusion = tmp_path / "conclusion.txt"
    conclusion.write_text("1. test conclusion\n")
    out = tmp_path / "diag.md"
    diag.main(["--data", str(tmp_path / "synth.csv"), "--folds", str(tmp_path / "folds.json"), "--config", str(art / "config.json"),
               "--w200", str(variant), "--results", str(tmp_path / "none"), "--conclusion", str(conclusion), "--out", str(out), "--draws", "2"])
    text = out.read_text()
    for heading in ("## 1. Within-student ranking", "## 2. Recovery by stratum", "## 3. Noise floor", "## 4. Alternative estimators",
                    "## 5. Window variant", "## Conclusion", "(a) window", "(b) group", "(c) number of candidates", "(d) chapter",
                    "BKT, full history", "Laplace accuracy, full history", "window 200 (variant)", "1. test conclusion"):
        assert heading in text, heading
    assert "| 0.00 | 1.0000 |" in text                                         # the noise floor starts at the oracle


def test_engine_window_option():
    assert GlassKTEngine().window == 50                                       # the contract default is untouched
    wide = GlassKTEngine(window=200)
    history = []
    for i in range(80):
        history = wide.update_and_diagnose(history, {"concept_id": i % 15, "required_concept_ids": [i % 15], "correct": i % 2,
                                                     "difficulty": 0.0})["history"]
    assert len(history) == 80 and len(GlassKTEngine().update_and_diagnose(history, {"concept_id": 1, "required_concept_ids": [1], "correct": 1})["history"]) == 50
    with pytest.raises(ValueError):
        GlassKTEngine(window=0)

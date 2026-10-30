"""eval/benchmark.py and eval/bottleneck_recovery.py (scripts, loaded by path)."""
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from glasskt.inference import DEFAULT_WEIGHTS
from glasskt.synth import generate, write_csv, write_folds

EVAL = Path(__file__).resolve().parents[1] / "eval"


def load(name):
    spec = importlib.util.spec_from_file_location(name, EVAL / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


recovery, benchmark = load("bottleneck_recovery"), load("benchmark")


def event(asked, truth, mastery, candidates):
    return {"asked": asked, "truth": truth, "candidates": candidates, "mastery": mastery}


def test_metrics_on_a_hand_checked_case():
    m = [0.5] * 15
    events = [event(3, 3, m, [3, 0]),      # truth asked, predicted asked    -> asked hit
              event(3, 3, m, [3, 0]),      # truth asked, predicted prereq   -> asked miss
              event(4, 0, m, [4, 0, 3]),   # truth prereq 0, predicted 0     -> exact hit
              event(4, 3, m, [4, 0, 3])]   # truth prereq 3, predicted 0     -> prereq class hit, id wrong
    out = recovery.metrics(events, [3, 0, 0, 0])
    assert out["n_events"] == 4
    assert out["top1"] == pytest.approx(0.5)
    assert out["prereq_recall"] == pytest.approx(1.0)               # both true-prereq events predicted a prereq
    assert out["prereq_precision"] == pytest.approx(2 / 3)          # 3 predicted prereq, 2 truly prereq
    assert out["balanced_acc"] == pytest.approx((0.5 + 1.0) / 2)    # asked recall 1/2, prereq recall 1
    assert out["exact_prereq_acc"] == pytest.approx(0.5)
    assert out["selection_score"] == pytest.approx((0.5 + 0.5) / 2)


def test_rules():
    m = [0.5] * 15
    m[0], m[3], m[4] = 0.2, 0.4, 0.6
    e = event(4, 0, m, [4, 0, 3])
    rng = np.random.default_rng(0)
    assert recovery.predict("always_asked", e, 0.0, rng) == 4
    assert recovery.predict("lowest_mastery", e, 0.0, rng) == 0
    assert recovery.predict("margin", e, 0.0, rng) == 0
    assert recovery.predict("margin", e, 0.5, rng) == 4         # gap 0.4 is not above delta 0.5
    assert recovery.predict("random_candidate", e, 0.0, rng) in (4, 0, 3)
    both = [e, event(4, 4, m, [4, 0, 3])]  # one event of each class, so every rate is defined
    assert recovery.evaluate("random_candidate", both * 10) == recovery.evaluate("random_candidate", both * 10)  # seeded
    # at delta 0 the margin rule and the lowest-mastery rule agree
    assert recovery.evaluate("margin", both, 0.0) == recovery.evaluate("lowest_mastery", both)


def test_recovery_end_to_end_on_a_small_dataset(tmp_path):
    result = generate(60, 42)
    write_csv(result.rows, tmp_path / "synth.csv")
    write_folds(result.groups, 42, tmp_path / "folds.json")
    art = tmp_path / "artifacts"
    art.mkdir()
    shutil.copy(DEFAULT_WEIGHTS, art / "glasskt_weights.pt")
    shutil.copy(DEFAULT_WEIGHTS.with_name("config.json"), art / "config.json")
    out = tmp_path / "recovery.csv"

    recovery.main(["--data", str(tmp_path / "synth.csv"), "--folds", str(tmp_path / "folds.json"),
                   "--config", str(art / "config.json"), "--out", str(out)])

    lines = out.read_text().strip().splitlines()[1:]
    rows = [dict(zip(recovery.FIELDS, line.split(","))) for line in lines]
    assert [r["rule"] for r in rows if r["split"].startswith("test")] == [
        "margin", "margin_delta0", "always_asked", "lowest_mastery", "random_candidate"]
    val = [r for r in rows if r["split"].startswith("val")]
    assert [float(r["delta"]) for r in val] == list(recovery.GRID)
    assert sum(r["chosen"] == "1" for r in val) == 1
    saved = json.loads((art / "config.json").read_text())["attribution"]
    assert saved["rule"] == "margin" and saved["delta"] in recovery.GRID
    assert saved["delta"] == [float(r["delta"]) for r in val if r["chosen"] == "1"][0]
    # the chosen delta is the best validation score, ties to the smaller delta
    scores = [float(r["selection_score"]) for r in val]
    assert saved["delta"] == recovery.GRID[max(range(len(scores)), key=lambda i: (round(scores[i], 4), -i))]


def test_benchmark_reports_both_paths(tmp_path):
    out = tmp_path / "latency.json"
    code = benchmark.main(["--calls", "40", "--out", str(out)])
    report = json.loads(out.read_text())
    assert code in (0, 1) and report["pass"] == (code == 0)
    assert report["history_length"] == 50 and report["threads"] == 1
    assert report["forward_only"]["n"] == 20 and report["attribution"]["n"] == 20
    for path in ("forward_only", "attribution"):
        assert 0 < report[path]["p50_ms"] <= report[path]["p95_ms"] <= report[path]["p99_ms"]

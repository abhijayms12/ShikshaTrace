"""eval/sample_complexity.py and eval/calibration.py (scripts, loaded by path)."""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from glasskt.inference import DEFAULT_WEIGHTS
from glasskt.synth import generate, write_csv, write_folds

EVAL = Path(__file__).resolve().parents[1] / "eval"
sys.path.insert(0, str(EVAL))


def load(name):
    spec = importlib.util.spec_from_file_location(name, EVAL / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sweep, calib = load("sample_complexity"), load("calibration")


def test_crossing_and_extrapolation():
    pts = [(4.0, 0.2), (8.0, 0.4), (16.0, 0.5)]
    status, x = sweep.crossing(pts, 0.3)
    assert status == "reached" and x == pytest.approx(2 ** 2.5)             # halfway between 4 and 8 on a log2 axis
    assert sweep.crossing(pts, 0.1) == ("at the first point", 4.0)
    assert sweep.crossing(pts, 0.6) == ("not reached", None)
    # last two points (8, 0.4) and (16, 0.5): +0.1 per doubling, so 0.6 needs one more doubling
    assert sweep.extrapolate(pts, 0.6) == pytest.approx(32.0)
    assert sweep.extrapolate([(4.0, 0.5), (8.0, 0.4)], 0.6) is None            # not rising: no extrapolation


def test_calibration_buckets_and_predictors():
    # two steps, 15 concepts: step 0 is perfectly predicted at concept 0 (evidence 0), step 1 is off by 0.2 at concept 1 (evidence 5)
    true = np.full((2, 15), 0.5)
    true[1, 2] = 0.9                                         # student mean of step 1 is 0.5267
    pred = true.copy()
    pred[1, 1] = 0.7
    evidence = np.zeros((2, 15), dtype=int)
    evidence[1, 1] = 5
    cal = calib.calibration(pred, true, evidence)
    by = {r["bucket"]: r for r in cal["overall"]}
    assert by["0"]["n_pairs"] == 29 and by["3+"]["n_pairs"] == 1 and by["1"]["n_pairs"] == 0 and by["1"]["model"] is None
    assert by["3+"]["model"] == pytest.approx(0.2)           # |0.7 - 0.5|
    mean_true = true[1].mean()
    assert by["3+"]["student_mean"] == pytest.approx(abs(mean_true - 0.5))
    assert by["3+"]["bias"] == pytest.approx(0.2)
    assert cal["per_concept"][1][3]["n"] == 1 and cal["per_concept"][1][0]["n"] == 1
    assert by["3+ without chapter openers"]["n_pairs"] == 1  # concept 1 is not a chapter opener
    wins = calib.beats(cal)
    assert by["3+"]["model"] > by["3+"]["student_mean"] and (1, "3+") not in wins["cells"]     # 0.2 error vs 0.027: a loss


def test_calibration_model_beats_student_mean_when_it_is_exact():
    rng = np.random.default_rng(0)
    true = rng.uniform(0.2, 0.8, (50, 15))
    evidence = np.full((50, 15), 4)
    cal = calib.calibration(true.copy(), true, evidence)       # a perfect model
    assert cal["overall"][3]["model"] == pytest.approx(0.0)
    assert calib.beats(cal)["buckets"] == ["3+"]
    flat = calib.calibration(np.repeat(true.mean(1, keepdims=True), 15, axis=1), true, evidence)
    assert flat["overall"][3]["model"] == pytest.approx(flat["overall"][3]["student_mean"])   # the student mean itself ties, so does not "beat"
    assert calib.beats(flat)["buckets"] == []


def small_dataset(tmp_path):
    result = generate(60, 42)
    write_csv(result.rows, tmp_path / "synth.csv")
    write_folds(result.groups, 42, tmp_path / "folds.json")
    art = tmp_path / "artifacts"
    art.mkdir()
    shutil.copy(DEFAULT_WEIGHTS, art / "glasskt_weights.pt")
    shutil.copy(DEFAULT_WEIGHTS.with_name("config.json"), art / "config.json")
    return art


def test_calibration_end_to_end(tmp_path):
    art = small_dataset(tmp_path)
    out = tmp_path / "cal.md"
    calib.main(["--data", str(tmp_path / "synth.csv"), "--folds", str(tmp_path / "folds.json"), "--config", str(art / "config.json"), "--out", str(out)])
    text = out.read_text()
    for part in ("## By evidence level, all concepts", "## By concept and evidence level", "## Verdict", "3+ without chapter openers", "model-mean RMSE"):
        assert part in text
    assert text.count("| ") > 60 and "evidence 3+" in text


def test_sweep_end_to_end_on_tiny_data(tmp_path):
    pytest.importorskip("matplotlib")
    conclusion = tmp_path / "c.txt"
    conclusion.write_text("a 3-line conclusion\n")
    sweep.main(["--lengths", "30", "50", "--n", "50", "--epochs", "2", "--work-dir", str(tmp_path / "work"),
                "--csv", str(tmp_path / "s.csv"), "--md", str(tmp_path / "s.md"), "--figure", str(tmp_path / "fig" / "s.png"),
                "--conclusion", str(conclusion)])
    import pandas as pd

    rows = pd.read_csv(tmp_path / "s.csv")
    assert sorted(rows["length"].unique()) == [30, 50] and set(rows["estimator"]) == {"GlassKT", "BKT"}
    assert (rows["resp_per_concept"] > 0).all()
    gl = rows[rows.estimator == "GlassKT"].sort_values("length")
    assert gl["resp_per_concept"].is_monotonic_increasing          # longer sequences, more data per concept
    assert (rows["level_rmse"] > 0).all() and rows["exact_prereq"].between(0, 1).all()
    for length in (30, 50):                                         # every student has exactly `length` rows
        df = pd.read_csv(tmp_path / "work" / f"L{length}" / "synth_15c.csv")
        assert (df.groupby("student_id").size() == length).all()
        cfg = json.loads((tmp_path / "work" / f"L{length}" / "config.json").read_text())
        assert cfg["train"]["max_len"] == min(length, 200)
    assert (tmp_path / "fig" / "s.png").stat().st_size > 5000
    md = (tmp_path / "s.md").read_text()
    for part in ("## Per length and estimator", "## Noise floor", "## Crossings", "a 3-line conclusion", "sample_complexity.png"):
        assert part in md

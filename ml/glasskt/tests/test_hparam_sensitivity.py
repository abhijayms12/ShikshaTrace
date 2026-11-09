"""Hyperparameter sensitivity study: the grid, the paired delta, resuming, and the default matching the trainer."""
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from glasskt.baselines import run_window_model, synth_windows
from glasskt.synth import generate, write_csv, write_folds

EVAL = Path(__file__).resolve().parents[1] / "eval"
sys.path.insert(0, str(EVAL))
spec = importlib.util.spec_from_file_location("hparam_cli", EVAL / "hparam_sensitivity.py")
hs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hs)


def tiny_dataset(tmp_path, n=60):
    result = generate(n, 42)
    write_csv(result.rows, tmp_path / "synth.csv")
    write_folds(result.groups, 42, tmp_path / "folds.json")
    return tmp_path / "synth.csv", tmp_path / "folds.json"


def test_grid_is_the_default_plus_seven_one_at_a_time_variants():
    grid = hs.study_grid()
    assert len(grid) == 8 and grid[0][0] == "default" and grid[0][2] == hs.DEFAULT
    for setting, value, cfg in grid[1:]:
        changed = [k for k in hs.DEFAULT if cfg[k] != hs.DEFAULT[k]]
        assert changed == [setting] and hs.fmt(cfg[setting]) == value
    assert len(grid) * len(hs.FOLDS) == 40


def row(setting, value, fold, auc, cap=0):
    return {"setting": setting, "value": value, "fold": fold, "auc": auc, "acc": 0.6, "f1": 0.6, "rmse": 0.48, "params": 1,
            "best_epoch": 3, "epochs_run": 8, "hit_epoch_cap": cap, "train_seconds": 1.0}


def test_summary_pairs_the_delta_by_fold():
    rows = [row("default", "default", k, a) for k, a in enumerate([0.60, 0.70, 0.80])]
    rows += [row("lr", "0.0001", k, a, cap=1) for k, a in enumerate([0.59, 0.67, 0.80])]   # diffs -0.01, -0.03, 0.0
    s = hs.build_summary(pd.DataFrame(rows)).set_index(["setting", "value"])
    r = s.loc[("lr", "0.0001")]
    assert r["delta_auc"] == pytest.approx(-0.04 / 3)
    assert r["delta_auc_paired_std"] == pytest.approx(pd.Series([-0.01, -0.03, 0.0]).std(ddof=1))
    assert r["auc_std"] == pytest.approx(pd.Series([0.59, 0.67, 0.80]).std(ddof=1))   # unpaired std differs from the paired one
    assert r["cap_hits"] == 3 and s.loc[("default", "default")]["delta_auc"] == 0.0
    assert hs.verdict(-0.04 / 3, 0.0153, 3) == "no clear change" and hs.verdict(0.05, 0.005, 5) == "better"


def test_a_resumed_run_skips_finished_rows(tmp_path):
    res = tmp_path / "r.csv"
    for k in (0, 1):
        hs.append_row(res, row("default", "default", k, 0.6))
    calls = []

    def fake(windows, cfg, max_epochs):
        calls.append(cfg)
        return {"auc": 0.6, "acc": 0.6, "f1": 0.6, "rmse": 0.5, "params": 1, "best_epoch": 1, "epochs_run": 2, "train_seconds": 0.1}

    n = hs.run_study(res, tmp_path / "none.csv", lambda fold: None, runner=fake, log=lambda *a: None, check=False)
    assert n == 38 and len(calls) == 38 and len(hs.finished(res)) == 40
    assert hs.run_study(res, tmp_path / "none.csv", lambda fold: None, runner=fake, log=lambda *a: None, check=False) == 0


def test_default_matches_the_trainer_and_the_reproduction_check(tmp_path):
    csv, folds = tiny_dataset(tmp_path)
    w = synth_windows(csv, folds, 0)
    ours = hs.run_one(w, hs.DEFAULT, max_epochs=2)
    theirs = run_window_model("glasskt", w, max_epochs=2)
    assert ours["auc"] == pytest.approx(theirs["auc"], abs=1e-9) and ours["params"] == theirs["params"] == 103640
    base = tmp_path / "b.csv"
    pd.DataFrame([{"dataset": "synthetic", "model": "glasskt", "fold": 0, "auc": round(theirs["auc"], 6)}]).to_csv(base, index=False)
    res = tmp_path / "r.csv"
    hs.append_row(res, hs.make_row("default", "default", 0, ours, 2))
    assert hs.check_reproduction(res, base, folds=(0,))[0] <= 1e-6
    pd.DataFrame([{"dataset": "synthetic", "model": "glasskt", "fold": 0, "auc": round(theirs["auc"], 6) + 0.01}]).to_csv(base, index=False)
    with pytest.raises(SystemExit):
        hs.check_reproduction(res, base, folds=(0,))

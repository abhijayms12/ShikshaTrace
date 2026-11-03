"""Baselines: DKT and SAKT, the shared windows, the results file, and the report. (pyKT adapters: test_pykt_adapter.py.)"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from glasskt.baselines import (DKT, MODELS, RESULT_FIELDS, SAKT, append_result, count_params, done_keys, run_window_model, synth_windows)
from glasskt.model import History
from glasskt.synth import generate, write_csv, write_folds

EVAL = Path(__file__).resolve().parents[1] / "eval"
sys.path.insert(0, str(EVAL))
spec = importlib.util.spec_from_file_location("baselines_cli", EVAL / "baselines.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def history(B=3, T=12, C=15, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = (torch.rand(B, T, C, generator=g) < 0.12).float()
    q[..., 0] = 1.0
    return History(q, torch.zeros(B, T), torch.randint(0, 2, (B, T), generator=g), torch.zeros(B, T, dtype=torch.long)), q.roll(-1, 1)


@pytest.mark.parametrize("make", [lambda: DKT(15), lambda: SAKT(15, max_len=50)], ids=["DKT", "SAKT"])
def test_models_are_causal_and_finite(make):
    torch.manual_seed(0)
    model = make().eval()
    h, q_next = history()
    out = model.step_logits(h, q_next, h.d)
    assert out.shape == (3, 12) and torch.isfinite(out).all()
    # changing the last steps must not change the prediction made at an earlier position
    h2 = History(h.q.clone(), h.d, h.correct.clone(), h.bucket)
    h2.q[:, 8:] = 1.0 - h2.q[:, 8:]
    h2.correct[:, 8:] = 1 - h2.correct[:, 8:]
    out2 = model.step_logits(h2, q_next, h.d)
    assert torch.allclose(out[:, :8], out2[:, :8], atol=1e-6)
    assert not torch.allclose(out[:, 9:], out2[:, 9:])
    assert count_params(model) > 1000 and isinstance(model.hyperparams(), dict)


@pytest.mark.parametrize("make", [lambda: DKT(15), lambda: SAKT(15, max_len=50)], ids=["DKT", "SAKT"])
def test_models_respond_to_the_answers(make):
    torch.manual_seed(0)
    model = make().eval()
    h, q_next = history()
    wrong = History(h.q, h.d, torch.zeros_like(h.correct), h.bucket)
    right = History(h.q, h.d, torch.ones_like(h.correct), h.bucket)
    assert not torch.allclose(model.step_logits(wrong, q_next), model.step_logits(right, q_next))


def tiny_dataset(tmp_path, n=60):
    result = generate(n, 42)
    write_csv(result.rows, tmp_path / "synth.csv")
    write_folds(result.groups, 42, tmp_path / "folds.json")
    return tmp_path / "synth.csv", tmp_path / "folds.json"


def test_all_window_models_score_the_identical_targets(tmp_path):
    csv, folds = tiny_dataset(tmp_path)
    windows = synth_windows(csv, folds, 0)
    outs = {name: run_window_model(name, windows, max_epochs=1) for name in ("dkt", "sakt", "glasskt")}
    assert len({(o["scoring"]["n_targets"], o["scoring"]["n_positive"]) for o in outs.values()}) == 1             # one target set, whatever the model
    w = windows["test"]
    expected = int(sum(l - max(nf, 1) for l, nf in zip(w.length, w.new_from)))   # each window scores steps new_from..length-1 once
    for name, o in outs.items():
        assert 0.0 <= o["auc"] <= 1.0 and 0.0 <= o["acc"] <= 1.0 and 0.0 <= o["rmse"] <= 1.0 and o["params"] > 0, name
        assert o["hyperparams"]["lr"] == 1e-3 and o["hyperparams"]["batch_size"] == 64 and o["hyperparams"]["seed"] == 42
        assert o["scoring"]["n_targets"] == expected, name
    assert outs["glasskt"]["params"] == 103640


def test_glasskt_through_the_shared_loop_matches_the_trainer(tmp_path):
    from glasskt.train import run_fold

    csv, folds = tiny_dataset(tmp_path)
    ours = run_window_model("glasskt", synth_windows(csv, folds, 0), max_epochs=2)
    theirs = run_fold(csv, folds, 0, out=tmp_path / "w" / "glasskt_weights.pt", results_dir=tmp_path / "res", max_epochs=2, log=lambda *a: None)["metrics"]
    assert ours["auc"] == pytest.approx(theirs["auc"], abs=1e-9) and ours["scoring"]["n_targets"] == theirs["n_targets"]


def test_results_file_is_appended_and_resumable(tmp_path):
    path = tmp_path / "r" / "baselines.csv"
    m = {"auc": 0.7, "acc": 0.6, "f1": 0.5, "rmse": 0.4, "params": 123, "train_seconds": 1.23}
    assert done_keys(path) == set()
    append_result(path, "synthetic", "dkt", 0, m, {"hidden": 64})
    append_result(path, "synthetic", "dkt", 1, m, {"hidden": 64})
    assert done_keys(path) == {("synthetic", "dkt", 0), ("synthetic", "dkt", 1)}
    df = pd.read_csv(path)
    assert list(df.columns) == RESULT_FIELDS and len(df) == 2
    assert json.loads(df.loc[0, "hyperparams_json"]) == {"hidden": 64}


def test_a_results_file_from_before_the_auc_pykt_column_is_migrated(tmp_path):
    path = tmp_path / "old.csv"
    old = [c for c in RESULT_FIELDS if c != "auc_pykt"]
    pd.DataFrame([{"dataset": "synthetic", "model": "bkt", "fold": 0, "auc": 0.6, "acc": 0.5, "f1": 0.4, "rmse": 0.5, "params": 60,
                   "train_seconds": 1.0, "hyperparams_json": "{}"}])[old].to_csv(path, index=False)
    m = {"auc": 0.7, "acc": 0.6, "f1": 0.5, "rmse": 0.4, "params": 123, "train_seconds": 1.23, "auc_pykt": 0.700004}
    append_result(path, "assist2009", "dkt", 0, m, {})
    df = pd.read_csv(path)
    assert list(df.columns) == RESULT_FIELDS and len(df) == 2
    assert df.loc[0, "auc"] == 0.6 and pd.isna(df.loc[0, "auc_pykt"]) and df.loc[1, "auc_pykt"] == pytest.approx(0.700004)
    assert done_keys(path) == {("synthetic", "bkt", 0), ("assist2009", "dkt", 0)}


def test_the_index_guard_stops_an_out_of_range_lookup_with_a_clear_message():
    from glasskt.baselines import check_embedding_indices, install_index_guards

    model = torch.nn.Sequential(torch.nn.Embedding(10, 4))
    guard = install_index_guards(model, "toy.")
    model(torch.tensor([[0, 3, 9]]))
    assert guard.seen == {"toy.0": [0, 9, 10]}
    with pytest.raises(IndexError, match=r"toy\.0: embedding index out of range: min 1, max 10, table size 10 .*1 entries >= table size"):
        model(torch.tensor([[1, 10]]))                       # one past the end: what a too-small num_c gives
    with pytest.raises(IndexError, match=r"min -1, max 3.*1 negative \(padding\) entries"):
        model(torch.tensor([[-1, 3]]))                       # padding that was never masked
    check_embedding_indices(torch.empty(0, dtype=torch.long), 5, "empty")   # nothing to look up is fine
    guard.remove()
    with pytest.raises(IndexError):
        model(torch.tensor([[10]]))                          # torch's own error once the guard is gone


def test_window_models_refuse_windows_that_do_not_match_the_model(tmp_path):
    from glasskt.baselines import check_windows

    csv, folds = tiny_dataset(tmp_path)
    w = synth_windows(csv, folds, 0)["test"]
    check_windows(w, 15, "ok")
    with pytest.raises(ValueError, match="15 concept columns, the model expects 12"):
        check_windows(w, 12, "small num_c")
    w.bucket[0, 0] = 9
    with pytest.raises(ValueError, match="steps buckets outside 0..7"):
        check_windows(w, 15, "bad bucket")


def fake_results():
    rng = np.random.default_rng(0)
    rows = []
    for dataset in ("synthetic", "assist2009"):
        for i, model in enumerate(MODELS):
            for fold in range(5):
                rows.append({"dataset": dataset, "model": model, "fold": fold, "auc": 0.6 + 0.02 * i + rng.normal(0, 0.003),
                             "acc": 0.6, "f1": 0.55 + 0.01 * i, "rmse": 0.5 - 0.01 * i, "params": 1000 * (i + 1), "train_seconds": 2.0,
                             "hyperparams_json": "{}"})
    return pd.DataFrame(rows)


def test_summary_uses_the_sample_std_over_folds():
    df = fake_results()
    s = cli.summarise(df)
    row = s[(s["dataset"] == "synthetic") & (s["model"] == "dkt")].iloc[0]
    values = df[(df["dataset"] == "synthetic") & (df["model"] == "dkt")]["auc"]
    assert row["auc_mean"] == pytest.approx(values.mean()) and row["auc_std"] == pytest.approx(values.std(ddof=1)) and row["n_folds"] == 5
    assert len(s) == 2 * len(MODELS)


def test_paper_table_bolds_the_best_per_column():
    table = cli.paper_table(cli.summarise(fake_results()))
    lines = table.splitlines()
    assert lines[0].startswith("| Model | Synthetic AUC | Synthetic ACC | Synthetic F1 | Synthetic RMSE | ASSIST2009 AUC")
    body = {l.split("|")[1].strip(): l.split("|")[2:-1] for l in lines[2:]}
    assert set(body) == {"BKT", "DKT", "DKVMN", "SAKT", "AKT", "GlassKT"}
    assert "**" in body["GlassKT"][0] and "**" not in body["BKT"][0]       # highest AUC is GlassKT
    assert "**" in body["GlassKT"][3] and "**" not in body["BKT"][3]       # lowest RMSE is GlassKT too
    assert sum("**" in row[0] for row in body.values()) == 1                # exactly one bold per column
    assert all(" ± " in cell for cell in body["DKT"])


def test_missing_dataset_cells_are_marked(tmp_path):
    df = fake_results()
    df = df[~((df["dataset"] == "assist2009") & (df["model"] == "akt"))]
    table = cli.paper_table(cli.summarise(df))
    assert "n/a" in [l for l in table.splitlines() if l.startswith("| AKT")][0]


def test_figure_is_written(tmp_path):
    pytest.importorskip("matplotlib")
    path = tmp_path / "fig" / "auc.png"
    cli.plot_auc(cli.summarise(fake_results()), path)
    assert path.stat().st_size > 5000

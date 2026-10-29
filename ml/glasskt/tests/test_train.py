import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import torch

import glasskt.train as train
from glasskt import load_qmatrix
from glasskt.model import load_model
from glasskt.qmatrix import qmatrix_sha256
from glasskt.synth import generate, make_folds, write_csv, write_folds
from glasskt.train import (
    TRAIN_COLUMNS, Seq, expected_calibration_error, load_sequences, make_windows, mastery_validity, pearson,
    predict_windows, spearman, _rankdata,
)

N = 40


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp("synth")
    res = generate(N, 42, load_qmatrix())
    write_csv(res.rows, d / "synth.csv")
    write_folds(res.groups, 42, d / "folds.json")
    return d, res


def test_training_reads_only_the_logged_columns(synth, monkeypatch):
    d, _ = synth
    assert not {"difficulty_true", "true_mastery", "true_bottleneck"} & set(TRAIN_COLUMNS)
    seen = []
    real = pd.read_csv
    monkeypatch.setattr(train.pd, "read_csv", lambda *a, **k: (seen.append(k.get("usecols")), real(*a, **k))[1])
    load_sequences(d / "synth.csv")
    assert seen == [TRAIN_COLUMNS]


def test_unverifiable_rows_are_excluded_and_logged_difficulty_is_used(synth):
    d, res = synth
    seqs = load_sequences(d / "synth.csv")
    assert sorted(seqs) == list(range(N))
    for sid, seq in seqs.items():
        verified = [r for r in res.rows if r["student_id"] == sid and r["correct"] in (0, 1)]
        assert len(seq.y) == len(verified)                                  # the -1 rows are gone
        assert set(seq.y.tolist()) <= {0, 1}
        assert np.allclose(seq.d, [r["difficulty_logged"] for r in verified], atol=1e-6)
        assert [int(i) for i in seq.steps] == [r["step"] for r in verified]
    assert any(r["correct"] == -1 for r in res.rows)                        # there were some to drop
    assert any(r["difficulty_logged"] != r["difficulty_true"] for r in res.rows)


def fake_seq(n, C=15):
    rng = np.random.default_rng(0)
    q = np.zeros((n, C), np.float32)
    q[np.arange(n), rng.integers(0, C, n)] = 1
    return Seq(q=q, d=np.zeros(n, np.float32), y=rng.integers(0, 2, n), bucket=np.zeros(n, np.int64), steps=np.arange(n))


def test_windows_are_50_long_with_stride_25_and_cover_each_target_once():
    w = make_windows({7: fake_seq(120)})
    assert w.length.tolist() == [50, 50, 50, 45]
    assert w.start.tolist() == [0, 25, 50, 75]
    assert w.new_from.tolist() == [0, 25, 25, 25]
    assert w.q.shape == (4, 50, 15)
    scored = sum(len(range(max(int(nf), 1), int(ln))) for nf, ln in zip(w.new_from, w.length))
    assert scored == 119                                                    # every target after the first step, once


def test_short_sequences_and_redundant_windows():
    w = make_windows({1: fake_seq(30), 2: fake_seq(50), 3: fake_seq(1), 4: fake_seq(2)})
    assert sorted(set(w.student.tolist())) == [1, 2, 4]                     # a single step has nothing to predict
    assert w.length[w.student == 2].tolist() == [50]                        # the second window would add nothing
    assert w.length[w.student == 4].tolist() == [2]


def test_every_verified_target_is_scored_exactly_once(synth):
    d, _ = synth
    seqs = load_sequences(d / "synth.csv")
    w = make_windows(seqs)
    from glasskt.model import GlassKT
    model = GlassKT(num_concepts=15, hidden=16, heads=2, layers=1)
    p, y = predict_windows(model, w, torch.device("cpu"))
    assert len(p) == len(y) == sum(len(s.y) - 1 for s in seqs.values())
    assert 0 < p.min() and p.max() < 1


def test_metric_helpers():
    assert _rankdata(np.array([10.0, 20.0, 20.0, 30.0])).tolist() == [1.0, 2.5, 2.5, 4.0]
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert spearman(x, x**3) == pytest.approx(1.0) and spearman(x, -x) == pytest.approx(-1.0)
    assert pearson(x, 2 * x + 1) == pytest.approx(1.0)
    assert np.isnan(pearson(x, np.ones(5)))
    assert expected_calibration_error(np.full(10, 0.7), np.array([1] * 7 + [0] * 3)) == pytest.approx(0.0)
    assert expected_calibration_error(np.full(10, 0.9), np.zeros(10)) == pytest.approx(0.9)
    rows = mastery_validity(np.random.default_rng(0).random((50, 15)), np.random.default_rng(1).random((50, 15)))
    assert [r["scope"] for r in rows] == ["pooled"] + [f"concept_{c}" for c in range(15)]


def test_qmatrix_hash(tmp_path, monkeypatch):
    monkeypatch.delenv("SHIKSHA_QMATRIX", raising=False)
    f = tmp_path / "q.json"
    f.write_text("{}")
    assert qmatrix_sha256(f) == hashlib.sha256(b"{}").hexdigest()
    assert len(qmatrix_sha256()) == 64
    monkeypatch.setenv("SHIKSHA_QMATRIX", str(f))
    assert qmatrix_sha256() == hashlib.sha256(b"{}").hexdigest()


@pytest.mark.parametrize("head", ["structured", "free"])
def test_train_fold_end_to_end_on_a_tiny_config(synth, tmp_path, head):
    d, _ = synth
    out = tmp_path / head / "glasskt_weights.pt"
    res = train.run_fold(d / "synth.csv", d / "folds.json", fold=0, head=head, hidden=16, heads=2, layers=1,
                         max_epochs=2, out=out, results_dir=tmp_path / "results", log=lambda *_: None)
    assert out.exists() and (out.parent / "config.json").exists()
    assert 0 <= res["metrics"]["auc"] <= 1 and np.isfinite(res["metrics"]["rmse"])

    cfg = json.loads((out.parent / "config.json").read_text())
    assert {"model", "num_concepts", "train", "qmatrix_sha256", "git", "learned"} <= set(cfg)
    assert cfg["num_concepts"] == 15 and cfg["model"]["head"] == head and cfg["train"]["seed"] == 42
    assert cfg["train"]["lr"] == 1e-3 and cfg["model"]["dropout"] == 0.2 and cfg["model"]["theta_init"] == 0.1
    assert cfg["qmatrix_sha256"] == qmatrix_sha256() and "sha" in cfg["git"]
    assert np.array(cfg["learned"]["decay_softplus_theta"]).shape == (1, 2)

    model = load_model(out, cfg["model"])
    assert model.beta.item() == pytest.approx(cfg["learned"]["beta"], abs=1e-6)

    results = pd.read_csv(tmp_path / "results" / "glasskt_train.csv")
    assert results.loc[0, "head"] == head and results.loc[0, "fold"] == 0
    assert {"auc", "acc", "f1", "rmse"} <= set(results.columns)
    validity_path = tmp_path / "results" / "glasskt_mastery_validity.csv"
    assert validity_path.exists() == (head == "structured")
    if head == "structured":
        validity = pd.read_csv(validity_path)
        assert len(validity) == 16 and validity.loc[0, "scope"] == "pooled"
        assert validity.loc[0, "ece"] == pytest.approx(res["metrics"]["ece"], abs=1e-5)


def test_results_csv_is_upserted_not_duplicated(tmp_path):
    path = tmp_path / "r.csv"
    train._upsert(path, [{"fold": 0, "head": "a", "seed": 1, "auc": 0.5}], ["fold", "head", "seed"])
    train._upsert(path, [{"fold": 0, "head": "b", "seed": 1, "auc": 0.6}], ["fold", "head", "seed"])
    train._upsert(path, [{"fold": 0, "head": "a", "seed": 1, "auc": 0.7}], ["fold", "head", "seed"])
    df = pd.read_csv(path)
    assert len(df) == 2 and df.loc[df["head"] == "a", "auc"].item() == 0.7


def test_folds_used_for_train_val_test_are_disjoint(synth):
    _, res = synth
    folds = make_folds(res.groups, 42)
    fold = 0
    val_fold = (fold + 1) % len(folds)
    train_ids = [s for k, f in enumerate(folds) if k not in (fold, val_fold) for s in f]
    assert not set(train_ids) & set(folds[fold]) and not set(train_ids) & set(folds[val_fold])
    assert not set(folds[fold]) & set(folds[val_fold])

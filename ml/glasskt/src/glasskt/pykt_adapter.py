"""Adapters between this repo and pyKT / pyBKT, so every baseline is scored on the same splits and targets.

  synthetic CSV  -> pyKT sequence files (`write_synth_for_pykt`), one directory per outer fold
  pyKT sequences -> GlassKT / DKT / SAKT windows (`windows_from_pykt`), multi-skill rows merged into a multi-hot step
  pyKT sequences -> pyBKT frames (`bkt_frames`)
  pyKT models (DKT, DKVMN, SAKT, AKT) trained with pyKT's own training loop and defaults (`run_pykt_model`)
  every model's predictions -> the same scored rows (`scored_targets`), checked label by label

pyKT quirks handled here, not hidden: its `turtle` import (a tkinter dependency some Pythons lack), its `torch.cuda`
tensors in the data loader (they fail without CUDA) and the tuple user ids its preprocessing writes under pandas 2
(which its own reader cannot parse). The patches change nothing about the models or the data. Needs
`pip install -e "./ml/glasskt[train,baselines]"` (pykt-toolkit, pyBKT and their pinned numpy, pandas and scikit-learn).
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .baselines import count_params, metrics_row, run_window_model
from .constants import SEED
from .model import steps_bucket
from .train import Seq, Windows, make_windows, seed_everything

# pyKT's own defaults: pykt-toolkit/configs/kt_config.json (version pinned in pyproject), batch size and epochs from its train_config.
PYKT_TRAIN = {"batch_size": 256, "num_epochs": 200, "optimizer": "adam", "seq_len": 200, "early_stopping_patience": 10}
PYKT_MODELS = {
    "dkt": {"learning_rate": 1e-3, "emb_size": 200, "dropout": 0.1},
    "dkvmn": {"learning_rate": 1e-3, "dim_s": 200, "size_m": 50, "dropout": 0.2},
    "sakt": {"learning_rate": 1e-3, "emb_size": 256, "num_attn_heads": 8, "dropout": 0.2, "num_en": 1},
    "akt": {"learning_rate": 1e-5, "d_model": 256, "n_blocks": 1, "dropout": 0.05, "d_ff": 256},
}
BKT_DEFAULTS = {"library": "pyBKT", "num_fits": 1, "seed": SEED, "parallel": False, "model": "standard BKT (prior, learn, slip, guess), pyBKT defaults"}


def ensure_pykt() -> types.ModuleType:
    """Import pykt, applying the two compatibility patches if (and only if) this machine needs them."""
    try:
        import tkinter  # noqa: F401
    except ImportError:  # pyKT's qdkt.py does `from turtle import forward`; a stub is enough
        stub = types.ModuleType("turtle")
        stub.forward = lambda *a, **k: None
        sys.modules.setdefault("turtle", stub)
    import pykt  # noqa: F401
    import pykt.datasets.data_loader as loader

    if not torch.cuda.is_available():  # the loader builds tensors with torch.cuda.FloatTensor, which needs a GPU
        loader.FloatTensor, loader.LongTensor = torch.FloatTensor, torch.LongTensor
    from pykt.preprocess import assist2009_preprocess, assist2017_preprocess

    for module in (assist2009_preprocess, assist2017_preprocess):
        module.write_txt = _write_txt_plain_ids(module.write_txt)
    return pykt


def _write_txt_plain_ids(write_txt):
    """Under pandas 2, `groupby(["user_id"])` keys are 1-tuples, so pyKT writes the user id as `('123',)`. Write `123`."""
    def wrapped(path, rows):
        for row in rows:
            row[0][0] = row[0][0].strip("(),' ")
        return write_txt(path, rows)
    return wrapped


# ---- our synthetic CSV -> pyKT sequence files -------------------------------------------------------------------------
def write_synth_for_pykt(csv_path, folds_path, fold: int, out_dir, dataset: str = "synth", maxlen: int | None = None) -> Path:
    """Write pyKT's processed files for outer fold `fold`: test = our fold k, validation = (k + 1) % 5, the rest train.

    One interaction per verified step (the unverifiable rows are dropped, as in train.py), with the asked concept
    as both the concept and the question id (the synthetic data has no question ids). pyKT's own
    `generate_sequences` pads and chunks, so the files are exactly what pyKT's preprocessing would produce. `maxlen`
    defaults to the longest sequence: no chunking, and no attention over padding, which only costs time.
    """
    ensure_pykt()
    from pykt.preprocess.split_datasets import generate_sequences

    folds = json.loads(Path(folds_path).read_text())["folds"]
    val_fold = (fold + 1) % len(folds)
    train_folds = [k for k in range(len(folds)) if k not in (fold, val_fold)]
    df = pd.read_csv(csv_path, usecols=["student_id", "step", "concept_id", "correct"])
    df = df[df["correct"] != -1].sort_values(["student_id", "step"])
    maxlen = maxlen or int(df.groupby("student_id").size().max())
    pykt_fold = {sid: (0 if k == val_fold else (-1 if k == fold else 1 + train_folds.index(k))) for k, ids in enumerate(folds) for sid in ids}

    rows = []
    for sid, g in df.groupby("student_id", sort=True):
        c = ",".join(str(int(x)) for x in g["concept_id"])
        rows.append({"fold": pykt_fold[int(sid)], "uid": int(sid), "questions": c, "concepts": c,
                     "responses": ",".join(str(int(x)) for x in g["correct"])})
    frame = pd.DataFrame(rows)
    keys = {"fold", "uid", "questions", "concepts", "responses"}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("*.pkl"):  # pyKT reuses these caches without looking at the CSVs
        stale.unlink()
    with contextlib.redirect_stdout(io.StringIO()):
        generate_sequences(frame[frame["fold"] != -1], keys, 3, maxlen).to_csv(out / "train_valid_sequences.csv", index=None)
        generate_sequences(frame[frame["fold"] == -1], keys, 3, maxlen).to_csv(out / "test_sequences.csv", index=None)
    num_c = int(df["concept_id"].max()) + 1
    config = {dataset: {"dpath": str(out), "num_q": num_c, "num_c": num_c, "input_type": ["questions", "concepts"], "max_concepts": 1,
                        "min_seq_len": 3, "maxlen": maxlen, "emb_path": "", "train_valid_original_file": "train_valid.csv",
                        "train_valid_file": "train_valid_sequences.csv", "folds": [0] + [1 + i for i in range(len(train_folds))],
                        "test_original_file": "test.csv", "test_file": "test_sequences.csv", "test_window_file": "test_window_sequences.csv"}}
    (out / "data_config.json").write_text(json.dumps(config, indent=4))
    return out / "data_config.json"


# ---- ASSISTments: pyKT's own preprocessing --------------------------------------------------------------------------------
def preprocess_assist(dataset: str, raw_csv, work_dir, subsample: float | None = None, seed: int = SEED, maxlen: int = 200,
                      kfold: int = 5) -> Path:
    """Run pyKT's standard preprocessing (data.txt, then its 80/20 test split and 5-fold train/valid split, max len 200).

    pyKT writes beside its input, so the raw file is first copied into `work_dir` as clean UTF-8: the ASSIST2009 file
    has five rows with stray bytes in `answer_text` (a column pyKT does not read) that stop pyKT's own reader. `subsample`
    keeps that fraction of the users (smoke tests only). Returns the path of data_config.json; skips the work if the
    processed files already exist, so a smoke run needs its own `work_dir`.
    """
    ensure_pykt()
    from pykt.preprocess.data_proprocess import process_raw_data
    from pykt.preprocess.split_datasets import main as split_main

    work = Path(work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    configf = work / "data_config.json"
    if (work / "test_sequences.csv").exists() and configf.exists() and configf.read_text().strip():
        return configf
    df = pd.read_csv(raw_csv, dtype=str, encoding="utf-8", encoding_errors="replace")
    user = {"assist2009": "user_id", "assist2017": "studentId"}[dataset]
    if subsample:
        users = df[user].drop_duplicates().sample(frac=subsample, random_state=seed)
        df = df[df[user].isin(set(users))]
    source = work / Path(raw_csv).name
    df.to_csv(source, index=False)
    configf.write_text("")
    with contextlib.redirect_stdout(io.StringIO()) as log:
        dname, writef = process_raw_data(dataset, {dataset: str(source)})
        split_main(dname, writef, dataset, str(configf), min_seq_len=3, maxlen=maxlen, kfold=kfold)
    (work / "preprocess.log").write_text(log.getvalue())
    return configf


def load_config(config_path, dataset: str) -> dict:
    return json.loads(Path(config_path).read_text())[dataset]


# ---- pyKT sequences -> our windows ------------------------------------------------------------------------------------------
def _split_ints(s: str) -> list[int]:
    return [int(float(x)) for x in str(s).split(",")]


def _chunk_steps(row) -> list[tuple[list[int], int]]:
    """The merged steps ([concepts], response) of one pyKT row (a chunk of at most maxlen rows).

    Padding (-1) is dropped. Rows flagged `is_repeat == 1` repeat the previous interaction for another of its
    concepts (pyKT expands multi-skill questions that way), so they join the previous step.
    """
    concepts, responses = _split_ints(row["concepts"]), _split_ints(row["responses"])
    repeats = _split_ints(row["is_repeat"]) if "is_repeat" in row and isinstance(row["is_repeat"], str) else [0] * len(concepts)
    steps: list[tuple[list[int], int]] = []
    for c, r, rep in zip(concepts, responses, repeats):
        if r == -1:
            continue
        if rep == 1 and steps:
            steps[-1][0].append(c)
        else:
            steps.append(([c], r))
    return steps


def sequences_from_pykt(csv_path, folds: set[int], num_concepts: int) -> dict[int, Seq]:
    """One Seq per pyKT row whose `fold` is in `folds`, with a multi-hot q for a multi-skill step.

    steps_since_last is derived inside the chunk (steps back to the step's first concept, 0 if unseen) and
    log-bucketed as in training; the difficulty is 0 (unknown).
    """
    df = pd.read_csv(csv_path)
    df = df[df["fold"].isin(folds)]
    seqs: dict[int, Seq] = {}
    for i, (_, row) in enumerate(df.iterrows()):
        steps = _chunk_steps(row)
        if len(steps) < 2:
            continue
        q = np.zeros((len(steps), num_concepts), dtype=np.float32)
        last: dict[int, int] = {}
        gap = np.zeros(len(steps), dtype=np.int64)
        for t, (cs, _) in enumerate(steps):
            q[t, cs] = 1.0
            gap[t] = t - last[cs[0]] if cs[0] in last else 0
            for c in cs:
                last[c] = t
        seqs[i] = Seq(q=q, d=np.zeros(len(steps), dtype=np.float32), y=np.array([r for _, r in steps], dtype=np.int64),
                      bucket=steps_bucket(gap), steps=np.arange(len(steps)))
    return seqs


def windows_from_pykt(csv_path, folds: set[int], num_concepts: int, maxlen: int = 200) -> Windows:
    """Each chunk is one window (pyKT chunks do not overlap), so every merged step after a chunk's first is scored once."""
    return make_windows(sequences_from_pykt(csv_path, folds, num_concepts), maxlen, maxlen, num_concepts)


def pykt_windows(config: dict, fold: int) -> dict[str, Windows]:
    """Train (every fold but `fold`), validation (`fold`) and test windows of a pyKT-processed dataset."""
    tv = Path(config["dpath"]) / config["train_valid_file"]
    n, maxlen = config["num_c"], config["maxlen"]
    return {"train": windows_from_pykt(tv, set(config["folds"]) - {fold}, n, maxlen), "val": windows_from_pykt(tv, {fold}, n, maxlen),
            "test": windows_from_pykt(Path(config["dpath"]) / config["test_file"], {-1}, n, maxlen)}


# ---- the scored rows: one target set for every model --------------------------------------------------------------------
@dataclass
class ScoredTargets:
    """The concept-level targets every model is scored on: pyKT's rows, except the first question of each chunk.

    pyKT scores each row but a chunk's first, so it would score the repeat rows of a multi-skill first question, for
    which a model that merges the question into one step has no prediction. Those rows are left out for all models.
    """
    keep: np.ndarray        # over the rows pyKT scores (rows 1..n-1 of each chunk, in file order): is it a target here?
    y: np.ndarray           # the labels of the targets
    repeat: np.ndarray      # the targets that repeat the previous row's question (is_repeat == 1)
    step_sizes: np.ndarray  # rows per merged step, over the merged steps a window scores


def scored_targets(csv_path, folds: set[int]) -> ScoredTargets:
    df = pd.read_csv(csv_path)
    keep, y, repeat, sizes = [], [], [], []
    for _, row in df[df["fold"].isin(folds)].iterrows():
        steps = _chunk_steps(row)
        flags = [s >= 1 for s, (cs, _) in enumerate(steps) for _ in cs]
        keep.extend(flags[1:])
        for cs, r in steps[1:]:
            y.extend([r] * len(cs))
            repeat.extend(j > 0 for j in range(len(cs)))
            sizes.append(len(cs))
    return ScoredTargets(np.array(keep, dtype=bool), np.array(y, dtype=np.int64), np.array(repeat, dtype=bool), np.array(sizes, dtype=np.int64))


def _score(p: np.ndarray, y: np.ndarray, t: ScoredTargets) -> dict:
    """Metrics on the shared targets; refuses predictions that are not aligned with them. A repeat row can see the same
    question's answer through the row before it, so the AUC without those rows is recorded too."""
    if not np.array_equal(y, t.y):
        raise ValueError(f"predictions are not aligned with the shared targets ({len(y)} labels, {len(t.y)} targets)")
    scoring = {"n_targets": int(len(y)), "n_positive": int(np.sum(y)), "n_repeat_rows": int(t.repeat.sum())}
    if t.repeat.any():
        scoring["auc_without_repeat_rows"] = round(metrics_row(p[~t.repeat], y[~t.repeat])["auc"], 6)
    return {**metrics_row(p, y), "scoring": scoring}


def score_pykt_rows(p: np.ndarray, y: np.ndarray, t: ScoredTargets) -> dict:
    """`p` and `y` cover every row pyKT scores."""
    return _score(p[t.keep], y[t.keep], t)


def run_glasskt_on_pykt(config: dict, fold: int, device: str = "cpu", epochs: int | None = None) -> dict:
    """GlassKT on a pyKT-processed dataset: a merged step's prediction stands for each of its concept rows."""
    targets = scored_targets(Path(config["dpath"]) / config["test_file"], {-1})

    def score(p, y):
        return _score(np.repeat(p, targets.step_sizes), np.repeat(y, targets.step_sizes), targets)

    return run_window_model("glasskt", pykt_windows(config, fold), num_concepts=config["num_c"], device=device, max_epochs=epochs, score=score)


# ---- pyKT models --------------------------------------------------------------------------------------------------------------
def pykt_predict(model, loader, name: str, device: str) -> tuple[np.ndarray, np.ndarray]:
    """Scores of every position pyKT evaluates (`smasks`), as pyKT's `evaluate` computes them but keeping the predictions."""
    from torch.nn.functional import one_hot

    ps, ts = [], []
    model.eval()
    with torch.no_grad():
        for data in loader:
            q, c, r = data["qseqs"].to(device), data["cseqs"].to(device), data["rseqs"].to(device)
            qshft, cshft, rshft = data["shft_qseqs"].to(device), data["shft_cseqs"].to(device), data["shft_rseqs"].to(device)
            sm = data["smasks"].to(device)
            cq, cc, cr = (torch.cat((x[:, 0:1], xs), dim=1) for x, xs in ((q, qshft), (c, cshft), (r, rshft)))
            if name == "dkt":
                y = (model(c.long(), r.long()) * one_hot(cshft.long(), model.num_c)).sum(-1)
            elif name == "dkvmn":
                y = model(cc.long(), cr.long())[:, 1:]
            elif name == "sakt":
                y = model(c.long(), r.long(), cshft.long())
            elif name == "akt":
                y = model(cc.long(), cr.long(), cq.long())[0][:, 1:]
            else:
                raise ValueError(name)
            ps.append(torch.masked_select(y, sm).cpu().numpy())
            ts.append(torch.masked_select(rshft, sm).cpu().numpy())
    return np.concatenate(ps), np.concatenate(ts)


def run_pykt_model(name: str, config_path, dataset: str, fold: int, work_dir, epochs: int | None = None, seed: int = SEED) -> dict:
    """Train one pyKT model with pyKT's defaults and its own loop (early stopping, patience 10, best validation AUC),
    then score the held-out test sequences. `fold` is the pyKT fold used as validation."""
    ensure_pykt()
    from pykt.datasets.init_dataset import init_dataset4train
    from pykt.models.init_model import init_model
    from pykt.models.train_model import train_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    all_config = json.loads(Path(config_path).read_text())
    cfg = all_config[dataset]
    hyper = dict(PYKT_MODELS[name])
    lr = hyper.pop("learning_rate")
    model_config = dict(hyper)
    if name == "sakt":
        model_config["seq_len"] = cfg["maxlen"]
    seed_everything(seed)
    train_loader, valid_loader, test_loader, _ = init_dataset4train(dataset, name, all_config, fold, PYKT_TRAIN["batch_size"])
    model = init_model(name, model_config, cfg, "qid")
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ckpt = Path(work_dir) / f"ckpt_{dataset}_{name}_{fold}"
    ckpt.mkdir(parents=True, exist_ok=True)
    n_epochs = epochs or PYKT_TRAIN["num_epochs"]
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()) as log:
        train_model(model, train_loader, valid_loader, n_epochs, opt, str(ckpt), None, None, save_model=True)
    seconds = time.time() - t0
    (ckpt / "train.log").write_text(log.getvalue())
    model.load_state_dict(torch.load(ckpt / "qid_model.ckpt", map_location=device))
    p, y = pykt_predict(model, test_loader, name, device)
    targets = scored_targets(Path(cfg["dpath"]) / cfg["test_file"], {-1})
    return {**score_pykt_rows(p, y, targets), "params": count_params(model), "train_seconds": round(seconds, 1),
            "hyperparams": {**PYKT_MODELS[name], "batch_size": PYKT_TRAIN["batch_size"], "max_epochs": n_epochs, "optimizer": "adam",
                            "patience": PYKT_TRAIN["early_stopping_patience"], "seed": seed, "emb_type": "qid", "seq_len": cfg["maxlen"],
                            "num_c": cfg["num_c"], "num_q": cfg["num_q"], "source": "pykt-toolkit configs/kt_config.json defaults"}}


# ---- pyBKT -----------------------------------------------------------------------------------------------------------------------
def bkt_frames(csv_path, folds: set[int], tag: str) -> pd.DataFrame:
    """Rows (user_id = one pyKT chunk, skill_name = concept, correct, order_id = position) of the chosen folds.

    Padding is dropped. `target` is True at every position after a chunk's first, the positions pyKT scores.
    """
    df = pd.read_csv(csv_path)
    df = df[df["fold"].isin(folds)]
    out = []
    for i, (_, row) in enumerate(df.iterrows()):
        concepts, responses = _split_ints(row["concepts"]), _split_ints(row["responses"])
        keep = [(c, r) for c, r in zip(concepts, responses) if r != -1]
        out.extend({"user_id": f"{tag}{i}", "skill_name": str(c), "correct": r, "order_id": t, "target": t > 0} for t, (c, r) in enumerate(keep))
    return pd.DataFrame(out)


def run_bkt(config_path, dataset: str, fold: int, seed: int = SEED) -> dict:
    """Fit pyBKT on the training folds (one standard BKT per concept, pyBKT defaults) and score the test sequences."""
    from pyBKT.models import Model

    cfg = load_config(config_path, dataset)
    tv = Path(cfg["dpath"]) / cfg["train_valid_file"]
    train = bkt_frames(tv, set(cfg["folds"]) - {fold}, "tr")
    test = bkt_frames(Path(cfg["dpath"]) / cfg["test_file"], {-1}, "te")
    defaults = {"user_id": "user_id", "skill_name": "skill_name", "correct": "correct", "order_id": "order_id"}
    model = Model(seed=seed, num_fits=BKT_DEFAULTS["num_fits"], parallel=BKT_DEFAULTS["parallel"])
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        model.fit(data=train[["user_id", "skill_name", "correct", "order_id"]], defaults=defaults)
        pred = model.predict(data=test[["user_id", "skill_name", "correct", "order_id"]])
    seconds = time.time() - t0
    prob = {(u, o): p for u, o, p in zip(pred["user_id"], pred["order_id"], pred["correct_predictions"])}
    fallback = float(train["correct"].mean())  # a concept never seen in training has no fitted model
    scored = test[test["target"]]
    p = np.array([prob.get((u, o), fallback) for u, o in zip(scored["user_id"], scored["order_id"])])
    targets = scored_targets(Path(cfg["dpath"]) / cfg["test_file"], {-1})
    missing = int(sum((u, o) not in prob for u, o in zip(scored["user_id"], scored["order_id"])))
    return {**score_pykt_rows(p, scored["correct"].to_numpy(), targets), "params": 4 * len(model.fit_model), "train_seconds": round(seconds, 1),
            "hyperparams": {**BKT_DEFAULTS, "skills_fitted": len(model.fit_model), "targets_without_a_model": missing}}

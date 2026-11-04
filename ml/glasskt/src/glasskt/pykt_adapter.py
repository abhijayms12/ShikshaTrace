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
import os
import re
import runpy
import shutil
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .baselines import check_embedding_indices, count_params, install_index_guards, metrics_row, run_window_model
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
PYKT_VERSION = "0.0.38"
VENDORED_PREDICT = Path(__file__).resolve().parents[2] / "vendor" / "pykt_wandb_predict.py"   # pyKT's examples/wandb_predict.py at v0.0.38
AUC_TOLERANCE = 1e-3     # our scorer against pyKT's own: a bigger gap fails the run
# The columns pyKT's ASSIST preprocessing reads; the copy it works on keeps only these (pyKT never looks at the others).
PYKT_COLUMNS = {"assist2009": ["order_id", "user_id", "problem_id", "skill_id", "correct"],
                "assist2015": ["user_id", "log_id", "sequence_id", "correct"],   # one concept (sequence_id) per row, no question ids
                "assist2017": ["studentId", "skill", "problemId", "startTime", "timeTaken", "correct"]}
USER_COLUMN = {"assist2009": "user_id", "assist2015": "user_id", "assist2017": "studentId"}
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
    from pykt.preprocess import assist2009_preprocess, assist2015_preprocess, assist2017_preprocess

    for module in (assist2009_preprocess, assist2015_preprocess, assist2017_preprocess):
        module.write_txt = _write_txt_plain_ids(module.write_txt)
    return pykt


def _write_txt_plain_ids(write_txt):
    """Two pyKT output quirks. Under pandas 2, `groupby(["user_id"])` keys are 1-tuples, so pyKT writes the user id as
    `('123',)`: write `123`. ASSIST2017's `timeTaken` is rounded to a float and written as `778000.0`, which pyKT's own
    reader (`int("778000.0")`) rejects: write `778000`. The two time lists (timestamps, use times) are the last two fields."""
    def wrapped(path, rows):
        for row in rows:
            row[0][0] = row[0][0].strip("(),' ")
            for k in (4, 5):
                if len(row) > k:
                    row[k] = [x[:-2] if x.endswith(".0") and x[:-2].lstrip("-").isdigit() else x for x in row[k]]
        return write_txt(path, rows)
    return wrapped


def set_pykt_device(device: str) -> None:
    """pyKT picks `cpu` or `cuda` once per module (`device = ...` at import). Point every loaded pyKT module at `device`
    (cpu, cuda or mps) so its training and evaluation loops, which move batches with that global, follow."""
    for name, module in list(sys.modules.items()):
        if not (name == "pykt" or name.startswith("pykt.")):
            continue
        current = getattr(module, "device", None)
        if isinstance(current, torch.device):   # train_model.py and akt.py hold a torch.device, the others a string
            module.device = torch.device(device)
        elif current in ("cpu", "cuda", "mps"):
            module.device = device
    _loss_for(device)


def _loss_for(device: str) -> None:
    """pyKT's `cal_loss` casts predictions and labels with `.double()`, which Apple's MPS cannot do. On MPS the same binary
    cross-entropy is computed in float32 (the DKT, DKVMN, SAKT and AKT branches of `cal_loss`, and nothing else); on every other
    device pyKT's own function is restored."""
    import importlib

    import torch.nn.functional as F

    tm = importlib.import_module("pykt.models.train_model")   # `pykt.models.train_model` as an attribute is the function of that name
    original = getattr(tm, "_cal_loss_original", None) or tm.cal_loss
    tm._cal_loss_original = original
    if device != "mps":
        tm.cal_loss = original
        return

    def cal_loss_float32(model, ys, r, rshft, sm, preloss=()):
        loss = F.binary_cross_entropy(torch.masked_select(ys[0], sm).float(), torch.masked_select(rshft, sm).float())
        return loss + preloss[0] if model.model_name.startswith("akt") else loss

    tm.cal_loss = cal_loss_float32


def on_device(loader, device: str):
    """The same loader (same dataset, batch size and order) with every batch moved to `device`. pyKT's loop never moves batches:
    with CUDA its data loader builds CUDA tensors directly, which the CPU patch in `ensure_pykt` replaces; for MPS the batches are
    moved here instead."""
    from torch.utils.data import DataLoader
    from torch.utils.data.dataloader import default_collate

    def collate(batch):
        return {k: v.to(device) for k, v in default_collate(batch).items()}

    return DataLoader(loader.dataset, batch_size=loader.batch_size, shuffle=False, collate_fn=collate)


def resolve_device(requested: str = "auto") -> str:
    """auto: CUDA if present, else Apple's MPS if present, else CPU."""
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"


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
    raw = Path(raw_csv)
    if work in (raw.absolute().parent, raw.resolve().parent):
        raise ValueError(f"work_dir {work} is the directory of the raw file: use a separate processed-data directory per dataset")
    manifest = {"dataset": dataset, "raw_name": raw.name, "raw_bytes": raw.stat().st_size, "subsample": subsample, "seed": seed,
                "maxlen": maxlen, "kfold": kfold, "pykt": PYKT_VERSION}
    if _processed_matches(work, manifest):
        return configf
    clear_processed(work, raw.name)   # never build on files from another run (a smoke run, other settings, a half-finished build)
    df = pd.read_csv(raw, dtype=str, usecols=PYKT_COLUMNS[dataset], encoding="utf-8", encoding_errors="replace")
    if subsample:
        users = df[USER_COLUMN[dataset]].drop_duplicates().sample(frac=subsample, random_state=seed)
        df = df[df[USER_COLUMN[dataset]].isin(set(users))]
    source = work / raw.name
    df.to_csv(source, index=False)
    del df
    configf.write_text("")
    with contextlib.redirect_stdout(io.StringIO()) as log:
        dname, writef = process_raw_data(dataset, {dataset: str(source)})
        split_main(dname, writef, dataset, str(configf), min_seq_len=3, maxlen=maxlen, kfold=kfold)
    (work / "preprocess.log").write_text(log.getvalue())
    manifest["index_report"] = index_report(configf, dataset)   # raises if the config's sizes do not cover the data
    (work / MANIFEST).write_text(json.dumps(manifest, indent=2))
    return configf


MANIFEST = "processed.json"
_PRODUCED = ("data.txt", "keyid2idx.json", "train_valid.csv", "train_valid_sequences.csv", "test.csv", "test_sequences.csv",
             "test_window_sequences.csv", "test_question_sequences.csv", "test_question_window_sequences.csv", "data_config.json",
             "preprocess.log", MANIFEST)


def clear_processed(work: Path, source_name: str | None = None) -> None:
    """Delete what a previous preprocessing (or run) left in `work`: pyKT's output files, their .pkl caches, checkpoints and the
    working copy of the raw CSV (`source_name`). Only those names; anything else in the directory is left alone."""
    for name in (*_PRODUCED, *([source_name] if source_name else [])):
        (work / name).unlink(missing_ok=True)
    for f in work.glob("*.pkl"):
        f.unlink()
    for d in [*work.glob("ckpt_*"), *work.glob("pykt_eval_*")]:
        shutil.rmtree(d, ignore_errors=True)


def _processed_matches(work: Path, manifest: dict) -> bool:
    """True only if `work` holds a finished preprocessing made with exactly these settings (same raw file, subsample, split, versions)."""
    saved, config = work / MANIFEST, work / "data_config.json"
    needed = (saved, config, work / "test_sequences.csv", work / "train_valid_sequences.csv")
    if not all(f.exists() for f in needed) or not config.read_text().strip():
        return False
    old = json.loads(saved.read_text())
    return all(old.get(k) == v for k, v in manifest.items())


def purge_pykt_caches(dpath) -> int:
    """Delete pyKT's `<file>_<folds>.pkl` caches. pyKT reuses them without comparing them with the CSV they came from, so a cache
    from another run (a smoke run, a different split) silently feeds the wrong sequences. Rebuilding costs seconds."""
    n = 0
    for f in Path(dpath).glob("*.pkl"):
        f.unlink()
        n += 1
    return n


def _id_range(csv_path, column: str) -> tuple[int, int, int]:
    """(smallest real id, largest id, padding entries) of a comma-separated id column of a pyKT sequence file."""
    lo, hi, pad = 10 ** 9, -1, 0
    for chunk in pd.read_csv(csv_path, usecols=[column], chunksize=20000):
        vals = np.array(",".join(chunk[column].astype(str)).split(","), dtype=np.float64).astype(np.int64)
        real = vals[vals != -1]
        pad += int((vals == -1).sum())
        if len(real):
            lo, hi = min(lo, int(real.min())), max(hi, int(real.max()))
    return lo, hi, pad


def _count_repeat_rows(csv_path) -> int:
    """Number of rows flagged `is_repeat == 1` (pyKT's extra rows for the further concepts of a multi-skill question)."""
    total = 0
    for chunk in pd.read_csv(csv_path, usecols=["is_repeat"], chunksize=20000):
        vals = np.array(",".join(chunk["is_repeat"].astype(str)).split(","), dtype=np.float64)
        total += int((vals == 1).sum())
    return total


def index_report(config_path, dataset: str) -> dict:
    """Largest concept and question id in ALL the sequence files (train+valid, test, test windows) against `num_c` / `num_q` in
    data_config.json. Raises if a real id would fall outside an embedding table sized from the config (ids must be 0..num - 1)."""
    cfg = load_config(config_path, dataset)
    dpath = Path(cfg["dpath"])
    report: dict = {"num_c": cfg["num_c"], "num_q": cfg["num_q"], "files": {}}
    for name in (cfg["train_valid_file"], cfg["test_file"], cfg.get("test_window_file", "")):
        if not name or not (dpath / name).exists():
            continue
        entry = {}
        columns = pd.read_csv(dpath / name, nrows=1).columns
        entry["repeat_rows"] = _count_repeat_rows(dpath / name) if "is_repeat" in columns else 0   # rows pyKT added for a multi-skill question
        for col, num in (("concepts", cfg["num_c"]), ("questions", cfg["num_q"])):
            if col not in columns:
                continue
            lo, hi, pad = _id_range(dpath / name, col)
            entry[col] = {"min": lo, "max": hi, "padding": pad}
            if lo < 0 or hi >= num:
                raise ValueError(f"{dataset}: {name} has {col} ids {lo}..{hi} but data_config.json says {'num_c' if col == 'concepts' else 'num_q'}"
                                 f" = {num} (valid 0..{num - 1}). The config does not belong to these files (a smoke run's config?)")
        report["files"][name] = entry
    report["max_concept_id"] = max(e["concepts"]["max"] for e in report["files"].values() if "concepts" in e)
    # the windows file repeats every test row once per window, so the repeat count is over the train+valid and test files
    report["repeat_rows"] = {name: e["repeat_rows"] for name, e in report["files"].items() if name != cfg.get("test_window_file")}
    return report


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
    chunk_keep: list        # per sequence (chunk) in file order: `keep` over that chunk's scored rows
    chunk_y: list           # per sequence: the labels of that chunk's scored rows (every row 1..n-1, kept or not)


def scored_targets(csv_path, folds: set[int]) -> ScoredTargets:
    df = pd.read_csv(csv_path)
    keep, y, repeat, sizes, chunk_keep, chunk_y = [], [], [], [], [], []
    for _, row in df[df["fold"].isin(folds)].iterrows():
        steps = _chunk_steps(row)
        flags = [s >= 1 for s, (cs, _) in enumerate(steps) for _ in cs]
        keep.extend(flags[1:])
        chunk_keep.append(np.array(flags[1:], dtype=bool))
        chunk_y.append(np.array([r for cs, r in steps for _ in cs][1:], dtype=np.int64))
        for cs, r in steps[1:]:
            y.extend([r] * len(cs))
            repeat.extend(j > 0 for j in range(len(cs)))
            sizes.append(len(cs))
    return ScoredTargets(np.array(keep, dtype=bool), np.array(y, dtype=np.int64), np.array(repeat, dtype=bool), np.array(sizes, dtype=np.int64),
                         chunk_keep, chunk_y)


def _score(p: np.ndarray, y: np.ndarray, t: ScoredTargets) -> dict:
    """Metrics on the shared targets; refuses predictions that are not aligned with them. A repeat row can see the same
    question's answer through the row before it, so the AUC without those rows is recorded too."""
    if not np.array_equal(y, t.y):
        raise ValueError(f"predictions are not aligned with the shared targets ({len(y)} labels, {len(t.y)} targets)")
    scoring = {"n_targets": int(len(y)), "n_positive": int(np.sum(y)), "n_repeat_rows": int(t.repeat.sum())}
    if t.repeat.any():
        scoring["auc_without_repeat_rows"] = round(metrics_row(p[~t.repeat], y[~t.repeat])["auc"], 6)
    return {**metrics_row(p, y), "scoring": scoring}


def score_pykt_parts(parts: list, t: ScoredTargets, who: str = "model") -> dict:
    """Score predictions given sequence by sequence: `parts[i] = (predictions, labels)` of sequence i at the positions pyKT's batch
    mask (`smasks`) selects, in test-file order. Each sequence is checked against its own rows of the test file (count and labels)
    before anything is pooled, so a mismatch names the sequence instead of surfacing as a mask of the wrong length. Returns the
    metrics on the shared targets, plus the AUC on every row pyKT scores (`scoring.auc_all_pykt_rows`) for the cross-check."""
    if len(parts) != len(t.chunk_keep):
        raise ValueError(f"{who}: predictions for {len(parts)} sequences but the test file has {len(t.chunk_keep)}. The loader and the CSV "
                         "disagree (a stale cache, or a .pkl / data_config.json from another run?)")
    ps, ys, p_all, y_all = [], [], [], []
    for i, ((p, y), keep, y_file) in enumerate(zip(parts, t.chunk_keep, t.chunk_y)):
        p, y = np.asarray(p, dtype=np.float64), np.asarray(y).astype(np.int64)
        if p.shape != keep.shape or y.shape != keep.shape:
            raise ValueError(f"{who}: sequence {i}: {p.shape[0]} predictions and {y.shape[0]} labels but the test file has {keep.shape[0]} "
                             "scored rows (shape mismatch between the batch mask and the CSV)")
        if not np.array_equal(y, y_file):
            raise ValueError(f"{who}: sequence {i}: the labels pyKT's loader produced differ from the test file's responses")
        ps.append(p[keep])
        ys.append(y[keep])
        p_all.append(p)
        y_all.append(y)
    out = _score(np.concatenate(ps), np.concatenate(ys), t)
    out["scoring"]["auc_all_pykt_rows"] = round(metrics_row(np.concatenate(p_all), np.concatenate(y_all))["auc"], 6)
    return out


def score_pykt_rows(p: np.ndarray, y: np.ndarray, t: ScoredTargets, who: str = "model") -> dict:
    """Flat variant (BKT): `p` and `y` cover every row pyKT scores, in file order. Split by sequence, then `score_pykt_parts`."""
    sizes = np.array([len(k) for k in t.chunk_keep])
    if len(p) != sizes.sum() or len(y) != sizes.sum():
        raise ValueError(f"{who}: {len(p)} predictions and {len(y)} labels but the test file has {sizes.sum()} scored rows")
    cuts = np.cumsum(sizes)[:-1]
    return score_pykt_parts(list(zip(np.split(np.asarray(p), cuts), np.split(np.asarray(y), cuts))), t, who)


def run_glasskt_on_pykt(config: dict, fold: int, device: str = "cpu", epochs: int | None = None) -> dict:
    """GlassKT on a pyKT-processed dataset: a merged step's prediction stands for each of its concept rows."""
    targets = scored_targets(Path(config["dpath"]) / config["test_file"], {-1})

    def score(p, y):
        return _score(np.repeat(p, targets.step_sizes), np.repeat(y, targets.step_sizes), targets)

    return run_window_model("glasskt", pykt_windows(config, fold), num_concepts=config["num_c"], device=device, max_epochs=epochs, score=score)


# ---- pyKT models --------------------------------------------------------------------------------------------------------------
def pykt_predict(model, loader, name: str, device: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Predictions and labels at every position pyKT evaluates (`smasks`), as pyKT's `evaluate` computes them, kept sequence by
    sequence: one (predictions, labels) per row of the loaded file, each cut with its own row of the same batch's mask."""
    from torch.nn.functional import one_hot

    parts = []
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
            y_np, t_np, sm_np = y.cpu().numpy(), rshft.cpu().numpy(), sm.cpu().numpy().astype(bool)
            parts.extend((y_np[i][sm_np[i]], t_np[i][sm_np[i]]) for i in range(len(sm_np)))
    return parts


class EpochProgress(io.StringIO):
    """Stands in for stdout while pyKT trains: keeps its output (for train.log) and watches for its per-epoch line
    `Epoch: N, validauc: ...`. After epoch `report_at` it echoes the time per epoch (mean over the epochs so far, validation included)
    and the projected time with no early stopping, per fold and for `folds_total` folds; then a one-line heartbeat every 10 epochs.
    pyKT stops early (patience 10), so the projection is a worst case: ASSIST2009 DKVMN stopped near epoch 65, AKT ran about 200."""

    def __init__(self, label: str, max_epochs: int, echo=print, folds_total: int = 5, report_at: int = 3, clock=time.time):
        super().__init__()
        self.label, self.max_epochs, self.echo, self.folds_total, self.report_at, self.clock = label, max_epochs, echo, folds_total, report_at, clock
        self.start = clock()
        self.per_epoch: float | None = None

    def write(self, s: str) -> int:
        hit = re.match(r"Epoch: (\d+),", s)
        if hit:
            n = int(hit.group(1))
            elapsed = self.clock() - self.start
            if n == self.report_at:
                self.per_epoch = elapsed / n
                fold_h = self.per_epoch * self.max_epochs / 3600
                self.echo(f"[progress] {self.label}: {self.per_epoch:.0f} s per epoch (mean of the first {n}, validation included). "
                          f"Worst case, no early stop ({self.max_epochs} epochs): {fold_h:.1f} h per fold, {fold_h * self.folds_total:.1f} h for "
                          f"{self.folds_total} folds.")
            elif n % 10 == 0:
                self.echo(f"[progress] {self.label}: epoch {n}, {elapsed / 60:.0f} min so far")
        return super().write(s)


class CrossCheckError(AssertionError):
    """Our scorer and pyKT's own `wandb_predict.py` disagree about a checkpoint's test AUC."""


def pykt_reference_auc(name: str, ckpt: Path, cfg: dict, dataset: str, fold: int, model_config: dict, work: Path) -> dict:
    """Run pyKT's own prediction script (`vendor/pykt_wandb_predict.py`, `--use_wandb 0`) on a trained checkpoint.

    The script reads `../configs/{wandb,data_config}.json` and `<save_dir>/config.json`; they are written into a temporary directory
    here, the script itself is not edited. Two things in the data config differ from the training one, both to keep the check cheap:
    the question-level files are dropped and the test-window file is pointed at the plain test file (the sliding-window file
    of ASSIST2017 has 115k rows). Returns pyKT's `testauc`, `testacc` and the number of scored rows it printed."""
    ensure_pykt()
    set_pykt_device("cpu")
    root = work / f"pykt_eval_{dataset}_{name}_{fold}"
    shutil.rmtree(root, ignore_errors=True)
    (root / "configs").mkdir(parents=True)
    (root / "examples").mkdir()
    data_cfg = {k: v for k, v in cfg.items() if k not in ("test_question_file", "test_question_window_file")}
    data_cfg["test_window_file"] = data_cfg["test_file"]
    (root / "configs" / "data_config.json").write_text(json.dumps({dataset: data_cfg}))
    (root / "configs" / "wandb.json").write_text(json.dumps({"api_key": ""}))
    (ckpt / "config.json").write_text(json.dumps({"model_config": model_config, "data_config": data_cfg, "train_config": {"seq_len": cfg["maxlen"]},
                                                  "params": {"model_name": name, "dataset_name": dataset, "emb_type": "qid", "fold": fold}}))
    argv, cwd, buf = sys.argv, Path.cwd(), io.StringIO()
    sys.argv = [str(VENDORED_PREDICT), "--save_dir", str(ckpt), "--use_wandb", "0", "--bz", str(PYKT_TRAIN["batch_size"])]
    os.chdir(root / "examples")
    try:
        with contextlib.redirect_stdout(buf):
            runpy.run_path(str(VENDORED_PREDICT), run_name="__main__")
    finally:
        os.chdir(cwd)
        sys.argv = argv
    out = buf.getvalue()
    (ckpt / "wandb_predict.log").write_text(out)
    hit, shape = re.search(r"testauc: ([0-9.eE+-]+), testacc: ([0-9.eE+-]+)", out), re.search(r"ts\.shape: \((\d+),\)", out)
    if not hit or not shape:
        raise CrossCheckError(f"could not read pyKT's AUC from its wandb_predict output (see {ckpt / 'wandb_predict.log'})")
    for f in ckpt.glob("*_predictions.txt"):
        f.unlink()   # one line per sequence; not needed once the AUC is read
    shutil.rmtree(root, ignore_errors=True)
    return {"auc_pykt": float(hit.group(1)), "acc_pykt": float(hit.group(2)), "n_rows_pykt": int(shape.group(1))}


def check_loaders(cfg: dict, fold: int, train_loader, valid_loader, test_loader) -> None:
    """Each loader must hold exactly the rows of its CSV: a mismatch means pyKT read a stale cache or another run's files."""
    dpath = Path(cfg["dpath"])
    tv = pd.read_csv(dpath / cfg["train_valid_file"], usecols=["fold"])["fold"]
    test_rows = len(pd.read_csv(dpath / cfg["test_file"], usecols=["fold"]))
    expected = {"train": int((tv.isin(set(cfg["folds"]) - {fold})).sum()), "valid": int((tv == fold).sum()), "test": test_rows}
    for what, loader in (("train", train_loader), ("valid", valid_loader), ("test", test_loader)):
        if len(loader.dataset) != expected[what]:
            raise ValueError(f"pyKT's {what} loader holds {len(loader.dataset)} sequences but {dpath} has {expected[what]} for fold {fold}: "
                             "stale cache or a data_config.json from another run")


def run_pykt_model(name: str, config_path, dataset: str, fold: int, work_dir, epochs: int | None = None, seed: int = SEED,
                   device: str = "cpu", crosscheck: bool = True) -> dict:
    """Train one pyKT model with pyKT's defaults and its own loop (early stopping, patience 10, best validation AUC),
    then score the held-out test sequences. `fold` is the pyKT fold used as validation.

    Training runs on `device` (cpu, cuda or mps); the test predictions are made on the CPU, so the scorer and pyKT's own
    `wandb_predict.py` evaluate the same weights the same way. Before anything is built the pyKT caches are deleted and the
    data config is checked against the data; every embedding lookup is range-checked; after scoring, our AUC on all the rows pyKT
    scores is compared with pyKT's own (`AUC_TOLERANCE`), and so is the AUC on the shared targets. A mismatch raises."""
    ensure_pykt()
    from pykt.datasets.init_dataset import init_dataset4train
    from pykt.models.init_model import init_model
    from pykt.models.train_model import train_model

    all_config = json.loads(Path(config_path).read_text())
    cfg = all_config[dataset]
    dpath = Path(cfg["dpath"])
    purge_pykt_caches(dpath)
    saved = dpath / MANIFEST
    report = json.loads(saved.read_text())["index_report"] if saved.exists() else index_report(config_path, dataset)
    hyper = dict(PYKT_MODELS[name])
    lr = hyper.pop("learning_rate")
    model_config = dict(hyper)
    if name == "sakt":
        model_config["seq_len"] = cfg["maxlen"]
    seed_everything(seed)
    set_pykt_device(device)
    train_loader, valid_loader, test_loader, _ = init_dataset4train(dataset, name, all_config, fold, PYKT_TRAIN["batch_size"])
    check_loaders(cfg, fold, train_loader, valid_loader, test_loader)
    if device == "mps":
        train_loader, valid_loader = on_device(train_loader, device), on_device(valid_loader, device)
    model = init_model(name, model_config, cfg, "qid")
    guard = install_index_guards(model, f"{name}.")
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ckpt = Path(work_dir) / f"ckpt_{dataset}_{name}_{fold}"
    ckpt.mkdir(parents=True, exist_ok=True)
    n_epochs = epochs or PYKT_TRAIN["num_epochs"]
    t0 = time.time()
    real_stdout = sys.stdout
    progress = EpochProgress(f"{dataset} {name} fold {fold}", n_epochs, echo=lambda m: print(m, file=real_stdout, flush=True))
    with contextlib.redirect_stdout(progress) as log:
        train_model(model, train_loader, valid_loader, n_epochs, opt, str(ckpt), None, None, save_model=True)
    seconds = time.time() - t0
    (ckpt / "train.log").write_text(log.getvalue())
    set_pykt_device("cpu")
    state = {k: v.cpu() for k, v in torch.load(ckpt / "qid_model.ckpt", map_location="cpu").items()}
    torch.save(state, ckpt / "qid_model.ckpt")   # CPU tensors, so pyKT's own loader (no map_location) can read it anywhere
    model.cpu().load_state_dict(state)
    targets = scored_targets(dpath / cfg["test_file"], {-1})
    result = score_pykt_parts(pykt_predict(model, test_loader, name, "cpu"), targets, f"{dataset} {name} fold {fold}")
    result.update({"params": count_params(model), "train_seconds": round(seconds, 1)})
    checks: dict = {}
    if crosscheck:
        ref = pykt_reference_auc(name, ckpt, cfg, dataset, fold, model_config, Path(work_dir))
        sc = result["scoring"]
        n_rows = int(sum(len(k) for k in targets.chunk_keep))   # every row pyKT scores
        checks = {"auc_pykt": ref["auc_pykt"], "acc_pykt": ref["acc_pykt"], "n_rows_pykt": ref["n_rows_pykt"],
                  "scorer_vs_pykt_all_rows": round(abs(sc["auc_all_pykt_rows"] - ref["auc_pykt"]), 7),
                  "shared_targets_vs_pykt": round(abs(result["auc"] - ref["auc_pykt"]), 7), "tolerance": AUC_TOLERANCE}
        result["auc_pykt"] = ref["auc_pykt"]
        problems = []
        if ref["n_rows_pykt"] != n_rows:
            problems.append(f"pyKT scored {ref['n_rows_pykt']} rows, our scorer saw {n_rows}")
        if checks["scorer_vs_pykt_all_rows"] > AUC_TOLERANCE:
            problems.append(f"our AUC on all rows pyKT scores is {sc['auc_all_pykt_rows']:.6f}, pyKT's own is {ref['auc_pykt']:.6f}")
        if problems:
            raise CrossCheckError(f"{dataset} {name} fold {fold}: AUC disagreement above {AUC_TOLERANCE}: " + "; ".join(problems))
        # Not an error: the reported AUC is on the shared targets, which leave out the repeat rows of a chunk's first question
        # (a pyKT model sees that question's answer through the row before it; the other models have no prediction for them).
        checks["shared_targets_gap_above_tolerance"] = checks["shared_targets_vs_pykt"] > AUC_TOLERANCE
        if checks["shared_targets_gap_above_tolerance"]:
            print(f"NOTE {dataset} {name} fold {fold}: AUC on the shared targets {result['auc']:.6f} vs pyKT's own {ref['auc_pykt']:.6f} "
                  f"(gap {checks['shared_targets_vs_pykt']:.5f}); our scorer on all rows pyKT scores gives {sc['auc_all_pykt_rows']:.6f}", flush=True)
    result["hyperparams"] = {**PYKT_MODELS[name], "batch_size": PYKT_TRAIN["batch_size"], "max_epochs": n_epochs, "optimizer": "adam",
                             "patience": PYKT_TRAIN["early_stopping_patience"], "seed": seed, "emb_type": "qid", "seq_len": cfg["maxlen"],
                             "num_c": cfg["num_c"], "num_q": cfg["num_q"], "source": "pykt-toolkit configs/kt_config.json defaults",
                             "device": device, "pykt_crosscheck": checks,
                             "index_ranges": guard.seen, "data_index_report": report}
    return result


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

"""Baselines for the handbook metrics table: DKT and SAKT written for this repo, plus shared helpers.

DKT and SAKT use exactly the data path GlassKT uses: `train.load_sequences` / `make_windows` (same windows,
same next-verified-step targets, same early stopping on validation AUC, same optimiser settings), so the
splits and the scored targets are identical. They read the same inputs (required-concept multi-hot, the
response) but, like the published models, not the logged difficulty or the steps-since-last bucket.

Hyperparameters are the defaults below; nothing is tuned. Needs the [train] extra.
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .constants import N_CONCEPTS, SEED
from .model import GlassKT, History
from .train import (MAX_LEN, STRIDE, Windows, classification_metrics, fit, load_sequences, make_windows, predict_windows,
                    seed_everything)

RESULT_FIELDS = ["dataset", "model", "fold", "auc", "auc_pykt", "acc", "f1", "rmse", "params", "train_seconds", "hyperparams_json"]
MODELS = ("bkt", "dkt", "dkvmn", "sakt", "akt", "glasskt")
DISPLAY = {"bkt": "BKT", "dkt": "DKT", "dkvmn": "DKVMN", "sakt": "SAKT", "akt": "AKT", "glasskt": "GlassKT"}

# Training settings shared by the models trained with our loop (the same as GlassKT's defaults).
TRAIN_DEFAULTS = {"lr": 1e-3, "batch_size": 64, "max_epochs": 50, "patience": 5, "seed": SEED, "max_len": MAX_LEN, "stride": STRIDE}


def _logit(p: torch.Tensor) -> torch.Tensor:
    p = p.clamp(1e-6, 1 - 1e-6)
    return torch.log(p) - torch.log1p(-p)


class DKT(nn.Module):
    """Deep knowledge tracing: a GRU over the interaction history, one probability per concept.

    Input at step t is the multi-hot of the required concepts, once for a right answer and once for a wrong
    one (2C values). The output at step t is a probability of success for every concept; the next item's
    probability is the mean over the concepts it requires.
    """

    def __init__(self, num_concepts: int = N_CONCEPTS, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.num_concepts, self.hidden, self.dropout_p = num_concepts, hidden, dropout
        self.gru = nn.GRU(2 * num_concepts, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, num_concepts)

    def hyperparams(self) -> dict:
        return {"architecture": "GRU", "hidden": self.hidden, "layers": 1, "dropout": self.dropout_p, "input": "multi-hot x response, 2C"}

    def step_logits(self, history: History, q_next: torch.Tensor, d_next: torch.Tensor | None = None) -> torch.Tensor:
        y = history.correct.float().unsqueeze(-1)
        x = torch.cat([history.q * y, history.q * (1 - y)], dim=-1)
        h, _ = self.gru(x)                                              # causal, so right padding is harmless
        probs = torch.sigmoid(self.out(self.drop(h)))                   # (B, T, C)
        p = (probs * q_next).sum(-1) / q_next.sum(-1).clamp_min(1.0)
        return _logit(p)


class SAKT(nn.Module):
    """Self-attentive knowledge tracing (Pandey and Karypis 2019): the next exercise attends over the past interactions.

    One block: query = exercise embedding of the next item, keys and values = interaction embeddings (concept x
    response, plus a position embedding) of steps 0..t, multi-head causal attention, residual + layer norm, a
    feed-forward layer, a linear output. Multi-concept items average the embeddings of their concepts.
    """

    def __init__(self, num_concepts: int = N_CONCEPTS, hidden: int = 64, heads: int = 4, dropout: float = 0.2, max_len: int = 200):
        super().__init__()
        self.num_concepts, self.hidden, self.heads, self.dropout_p, self.max_len = num_concepts, hidden, heads, dropout, max_len
        self.exercise = nn.Embedding(num_concepts, hidden)
        self.interaction = nn.Embedding(2 * num_concepts, hidden)       # index c + C * response
        self.position = nn.Embedding(max_len, hidden)
        self.attn = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.norm1, self.norm2 = nn.LayerNorm(hidden), nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 1)

    def hyperparams(self) -> dict:
        return {"architecture": "1 self-attention block", "hidden": self.hidden, "heads": self.heads, "dropout": self.dropout_p,
                "max_len": self.max_len}

    def step_logits(self, history: History, q_next: torch.Tensor, d_next: torch.Tensor | None = None) -> torch.Tensor:
        q, y = history.q, history.correct.float().unsqueeze(-1)
        T = q.shape[1]
        n = q.sum(-1, keepdim=True).clamp_min(1.0)
        weight = self.interaction.weight
        inter = ((q * (1 - y)) @ weight[: self.num_concepts] + (q * y) @ weight[self.num_concepts:]) / n
        inter = self.drop(inter + self.position(torch.arange(T, device=q.device))[None])
        n_next = q_next.sum(-1, keepdim=True).clamp_min(1.0)
        query = (q_next @ self.exercise.weight) / n_next
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q.device), diagonal=1)   # a step sees itself and the past
        a, _ = self.attn(query, inter, inter, attn_mask=mask, need_weights=False)
        x = self.norm1(query + self.drop(a))
        x = self.norm2(x + self.drop(self.ffn(x)))
        return self.out(x).squeeze(-1)


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


# ---- index guards: nothing reaches an embedding table out of range -------------------------------------------------------
def check_embedding_indices(idx: torch.Tensor, size: int, where: str) -> None:
    """Raise a clear error unless 0 <= idx < size for every entry (a negative index is padding that was never masked)."""
    if idx.numel() == 0:
        return
    lo, hi = int(idx.min()), int(idx.max())
    if lo < 0 or hi >= size:
        raise IndexError(f"{where}: embedding index out of range: min {lo}, max {hi}, table size {size} (valid 0..{size - 1})"
                         + (f"; {int((idx < 0).sum())} negative (padding) entries" if lo < 0 else "")
                         + (f"; {int((idx >= size).sum())} entries >= table size" if hi >= size else ""))


class IndexGuard:
    """Checks 0 <= index < table size before every nn.Embedding lookup in a model, on every forward pass, and keeps the
    largest and smallest index each table has seen (`seen`: name -> [min, max, table size]) for the run log."""

    def __init__(self, model: nn.Module, label: str = ""):
        self.seen: dict[str, list[int]] = {}
        self.handles = [m.register_forward_pre_hook(self._hook(label + (n or type(m).__name__)))
                        for n, m in model.named_modules() if isinstance(m, nn.Embedding)]

    def _hook(self, name: str):
        def hook(module: nn.Embedding, args):
            idx = args[0]
            check_embedding_indices(idx, module.num_embeddings, name)
            if idx.numel():
                lo, hi = int(idx.min()), int(idx.max())
                seen = self.seen.setdefault(name, [lo, hi, module.num_embeddings])
                seen[0], seen[1] = min(seen[0], lo), max(seen[1], hi)
        return hook

    def remove(self) -> None:
        for h in self.handles:
            h.remove()

    def report(self) -> str:
        return "; ".join(f"{n}: indices {lo}..{hi} of table size {size}" for n, (lo, hi, size) in self.seen.items())


def install_index_guards(model: nn.Module, label: str = "") -> IndexGuard:
    return IndexGuard(model, label)


def check_windows(w: Windows, num_concepts: int, where: str) -> None:
    """The model inputs a window set feeds: one multi-hot column per concept, responses in {0, 1}, buckets inside the 8 steps buckets."""
    if w.q.shape[-1] != num_concepts:
        raise ValueError(f"{where}: windows have {w.q.shape[-1]} concept columns, the model expects {num_concepts}")
    if len(w.y) and (w.y.min() < 0 or w.y.max() > 1):
        raise ValueError(f"{where}: responses outside {{0, 1}}: min {w.y.min()}, max {w.y.max()}")
    if len(w.y) and (w.bucket.min() < 0 or w.bucket.max() > 7):
        raise ValueError(f"{where}: steps buckets outside 0..7: min {w.bucket.min()}, max {w.bucket.max()}")


def metrics_row(p: np.ndarray, y: np.ndarray) -> dict:
    m = classification_metrics(np.asarray(p, dtype=np.float64), np.asarray(y))
    return {k: m[k] for k in ("auc", "acc", "f1", "rmse")}


# ---- training any model that has `step_logits` on windows ----------------------------------------------------------
def score_targets(p: np.ndarray, y: np.ndarray) -> dict:
    return {**metrics_row(p, y), "scoring": {"n_targets": int(len(y)), "n_positive": int(np.sum(y))}}


def train_and_score(model: nn.Module, train: Windows, val: Windows, test: Windows, hyper: dict | None = None,
                    device: str = "cpu", log=lambda *a: None, score=score_targets) -> dict:
    """Fit with early stopping on validation AUC (train.fit) and score every test target once (train.predict_windows).
    The caller seeds before building the model, as train.run_fold does, so GlassKT reproduces results/glasskt_train.csv."""
    hyper = {**TRAIN_DEFAULTS, **(hyper or {})}
    model.to(device)
    t0 = time.time()
    info = fit(model, train, val, torch.device(device), hyper["lr"], hyper["batch_size"], hyper["max_epochs"], hyper["patience"],
               hyper["seed"], log)
    seconds = time.time() - t0
    p, y = predict_windows(model, test, torch.device(device))
    return {**score(p, y), "params": count_params(model), "train_seconds": round(seconds, 1), "best_epoch": info["best_epoch"],
            "epochs_run": info["epochs_run"]}


def synth_windows(csv_path, folds_path, fold: int, num_concepts: int = N_CONCEPTS, max_len: int = MAX_LEN, stride: int = STRIDE):
    """The windows train.run_fold builds: test fold `fold`, validation fold (fold + 1) % k, the rest train."""
    folds = json.loads(Path(folds_path).read_text())["folds"]
    val_fold = (fold + 1) % len(folds)
    train_ids = [s for k, f in enumerate(folds) if k not in (fold, val_fold) for s in f]
    return {name: make_windows(load_sequences(csv_path, ids, num_concepts), max_len, stride, num_concepts)
            for name, ids in (("train", train_ids), ("val", folds[val_fold]), ("test", folds[fold]))}


def run_window_model(name: str, windows: dict, num_concepts: int = N_CONCEPTS, device: str = "cpu", log=lambda *a: None,
                     max_epochs: int | None = None, score=score_targets) -> dict:
    """Train DKT, SAKT or GlassKT on prepared windows with the shared settings. Returns one result row's metrics."""
    seed_everything(SEED)
    if name == "dkt":
        model = DKT(num_concepts)
    elif name == "sakt":
        model = SAKT(num_concepts, max_len=windows["train"].q.shape[1])
    elif name == "glasskt":
        model = GlassKT(num_concepts)
    else:
        raise ValueError(f"{name} is not trained with the shared loop")
    for split, w in windows.items():
        check_windows(w, num_concepts, f"{name} {split} windows")
    guard = install_index_guards(model, f"{name}.")
    hyper_in = {"max_epochs": max_epochs} if max_epochs else None
    out = train_and_score(model, windows["train"], windows["val"], windows["test"], hyper_in, device=device, log=log, score=score)
    out["index_ranges"] = guard.seen
    hyper = model.hyperparams() if hasattr(model, "hyperparams") else model.config()
    out["hyperparams"] = {**hyper, **TRAIN_DEFAULTS, **(hyper_in or {}), "num_concepts": num_concepts, "max_len": windows["train"].q.shape[1]}
    return out


# ---- results file ----------------------------------------------------------------------------------------------------
def done_keys(path: str | Path) -> set[tuple[str, str, int]]:
    p = Path(path)
    if not p.exists():
        return set()
    with p.open(newline="", encoding="utf-8") as f:
        return {(r["dataset"], r["model"], int(r["fold"])) for r in csv.DictReader(f)}


def append_result(path: str | Path, dataset: str, model: str, fold: int, m: dict, hyper: dict) -> None:
    """Append one row (creating the file and header if needed). Written as soon as a run finishes, so a crash loses nothing."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    _migrate_header(p)
    new = not p.exists()
    row = {"dataset": dataset, "model": model, "fold": fold, **{k: round(float(m[k]), 6) for k in ("auc", "acc", "f1", "rmse")},
           "auc_pykt": "" if m.get("auc_pykt") is None else round(float(m["auc_pykt"]), 6),
           "params": int(m["params"]), "train_seconds": round(float(m["train_seconds"]), 1),
           "hyperparams_json": json.dumps(hyper, sort_keys=True, default=_jsonable)}
    with p.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def _migrate_header(p: Path) -> None:
    """Rewrite a results file written before a column existed so every row has every column (the new cells are empty)."""
    if not p.exists():
        return
    with p.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames == RESULT_FIELDS:
            return
        rows = list(reader)
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in RESULT_FIELDS} for r in rows)


def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return None if math.isnan(float(x)) else float(x)
    return str(x)

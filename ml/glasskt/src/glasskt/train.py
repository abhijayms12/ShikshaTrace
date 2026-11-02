"""Train and evaluate GlassKT on the synthetic students.

    python -m glasskt.train --fold 0 [--head structured|free] [--lr 1e-3] [--hidden 64] [--dropout 0.2]
                            [--theta_init 0.1] [--seed 42] [--out artifacts/glasskt_weights.pt]

Fold k is the test fold, fold (k + 1) % 5 is the validation fold used for early stopping, the other
three train. Training only ever sees the logged columns (`difficulty_logged`, never `difficulty_true`,
`true_mastery` or `true_bottleneck`); `true_mastery` is read afterwards, by evaluation code only.
Needs the [train] extra (pandas, scikit-learn).
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score

from .constants import N_CONCEPTS, SEED
from .model import GlassKT, History, save_weights, steps_bucket
from .qmatrix import qmatrix_sha256

MAX_LEN = 50
STRIDE = 25
# The only columns training may read. Never difficulty_true, true_mastery or true_bottleneck.
TRAIN_COLUMNS = ["student_id", "step", "required_concept_ids", "correct", "difficulty_logged", "steps_since_last"]


# ---- data -------------------------------------------------------------------------------------------

@dataclass
class Seq:
    """One student's verified steps (correct == -1 rows are dropped), oldest first."""
    q: np.ndarray        # (n, C) multi-hot required concepts
    d: np.ndarray        # (n,) logged difficulty
    y: np.ndarray        # (n,) correct, 0/1
    bucket: np.ndarray   # (n,) steps_since_last log bucket
    steps: np.ndarray    # (n,) original step index in the CSV


def load_sequences(csv_path, students=None, num_concepts: int = N_CONCEPTS) -> dict[int, Seq]:
    df = pd.read_csv(csv_path, usecols=TRAIN_COLUMNS)
    df = df[df["correct"] != -1]
    if students is not None:
        df = df[df["student_id"].isin(set(students))]
    df = df.sort_values(["student_id", "step"])
    parsed: dict[str, list[int]] = {}
    seqs: dict[int, Seq] = {}
    for sid, g in df.groupby("student_id", sort=True):
        q = np.zeros((len(g), num_concepts), dtype=np.float32)
        for i, raw in enumerate(g["required_concept_ids"]):
            q[i, parsed.setdefault(raw, json.loads(raw))] = 1.0
        seqs[int(sid)] = Seq(
            q=q, d=g["difficulty_logged"].to_numpy(np.float32), y=g["correct"].to_numpy(np.int64),
            bucket=steps_bucket(g["steps_since_last"].to_numpy(np.int64)), steps=g["step"].to_numpy(np.int64),
        )
    return seqs


def load_true_mastery(csv_path, students) -> dict[int, np.ndarray]:
    """EVALUATION ONLY. True mastery after each verified step, aligned with `load_sequences` rows."""
    df = pd.read_csv(csv_path, usecols=["student_id", "step", "correct", "true_mastery"])
    df = df[(df["correct"] != -1) & df["student_id"].isin(set(students))].sort_values(["student_id", "step"])
    return {int(sid): np.array([json.loads(s) for s in g["true_mastery"]], dtype=np.float32)
            for sid, g in df.groupby("student_id", sort=True)}


@dataclass
class Windows:
    q: np.ndarray         # (N, L, C)
    d: np.ndarray         # (N, L)
    y: np.ndarray         # (N, L)
    bucket: np.ndarray    # (N, L)
    length: np.ndarray    # (N,) valid steps
    new_from: np.ndarray  # (N,) first position not already covered by the student's earlier window
    student: np.ndarray   # (N,)
    start: np.ndarray     # (N,) index of the window's first step in the student's verified sequence

    def __len__(self) -> int:
        return len(self.length)


def make_windows(seqs: dict[int, Seq], max_len: int = MAX_LEN, stride: int = STRIDE, num_concepts: int = N_CONCEPTS) -> Windows:
    """Sliding windows of at most `max_len` steps every `stride` steps (windows of one step cannot
    predict anything and a window that adds nothing beyond the previous one is skipped)."""
    cols = {k: [] for k in ("q", "d", "y", "bucket", "length", "new_from", "student", "start")}
    for sid, s in seqs.items():
        n = len(s.y)
        prev_end = -1
        for start in range(0, n - 1, stride):
            end = min(start + max_len, n)
            if end - 1 <= prev_end:
                continue
            pad = max_len - (end - start)
            cols["q"].append(np.pad(s.q[start:end], ((0, pad), (0, 0))))
            for name in ("d", "y", "bucket"):
                cols[name].append(np.pad(getattr(s, name)[start:end], (0, pad)))
            cols["length"].append(end - start)
            cols["new_from"].append(0 if prev_end < 0 else prev_end - start + 1)
            cols["student"].append(sid)
            cols["start"].append(start)
            prev_end = end - 1
    if not cols["length"]:
        raise ValueError("no windows: the sequences are too short")
    return Windows(
        q=np.stack(cols["q"]).astype(np.float32), d=np.stack(cols["d"]).astype(np.float32),
        y=np.stack(cols["y"]).astype(np.int64), bucket=np.stack(cols["bucket"]).astype(np.int64),
        length=np.array(cols["length"]), new_from=np.array(cols["new_from"]),
        student=np.array(cols["student"]), start=np.array(cols["start"]),
    )


def _batch(w: Windows, idx, device):
    """History plus the shifted next-item tensors: position t predicts step t + 1."""
    q, d, y = (torch.from_numpy(a[idx]).to(device) for a in (w.q, w.d, w.y))
    hist = History(q=q, d=d, correct=y, bucket=torch.from_numpy(w.bucket[idx]).to(device),
                   lengths=torch.from_numpy(w.length[idx]).to(device))
    pad = lambda x: torch.cat([x[:, 1:], torch.zeros_like(x[:, :1])], dim=1)  # noqa: E731
    return hist, pad(q), pad(d), pad(y)


# ---- metrics ---------------------------------------------------------------------------------------

def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank)."""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    start = np.cumsum(counts) - counts + 1
    return (start + (counts - 1) / 2)[inverse]


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return pearson(_rankdata(a), _rankdata(b))


def expected_calibration_error(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    which = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[which == b].mean() - p[which == b].mean()) * (which == b).sum() / len(p)
                     for b in range(bins) if (which == b).any()))


def classification_metrics(p: np.ndarray, y: np.ndarray) -> dict:
    hard = (p >= 0.5).astype(int)
    return {"auc": float(roc_auc_score(y, p)), "acc": float((hard == y).mean()), "f1": float(f1_score(y, hard)),
            "rmse": float(np.sqrt(np.mean((p - y) ** 2))), "ece": expected_calibration_error(p, y), "n_targets": int(len(y))}


def mastery_validity(pred: np.ndarray, true: np.ndarray) -> list[dict]:
    """Spearman and Pearson between predicted and true mastery, pooled and per concept. (K, C) inputs."""
    rows = [{"scope": "pooled", "spearman": spearman(pred.ravel(), true.ravel()),
             "pearson": pearson(pred.ravel(), true.ravel()), "n": int(pred.size)}]
    for c in range(pred.shape[1]):
        rows.append({"scope": f"concept_{c}", "spearman": spearman(pred[:, c], true[:, c]),
                     "pearson": pearson(pred[:, c], true[:, c]), "n": int(pred.shape[0])})
    return rows


# ---- train / evaluate -------------------------------------------------------------------------------

@torch.no_grad()
def predict_windows(model: GlassKT, w: Windows, device, batch_size: int = 256, collect_mastery: bool = False):
    """Next-step probabilities for every target a window is first to cover (each target once), and
    optionally the mastery state after every step it is first to cover, with (window, position) indices."""
    model.eval()
    probs, labels, states, where = [], [], [], []
    pos = torch.arange(w.q.shape[1], device=device)[None, :]
    for lo in range(0, len(w), batch_size):
        idx = np.arange(lo, min(lo + batch_size, len(w)))
        hist, q_next, d_next, y_next = _batch(w, idx, device)
        if collect_mastery:
            h = model.encode(hist)
            m = model.state_mastery(h, hist)
            p = torch.sigmoid(model.next_logits(h, m, q_next, d_next))
        else:  # any model with step_logits (GlassKT computes exactly the lines above; the baselines have only this)
            p = torch.sigmoid(model.step_logits(hist, q_next, d_next))
        length = hist.lengths[:, None]
        new_from = torch.from_numpy(w.new_from[idx]).to(device)[:, None]
        ok = (pos + 1 < length) & (pos + 1 >= new_from.clamp_min(1))     # position t scores target t + 1
        probs.append(p[ok].cpu())
        labels.append(y_next[ok].cpu())
        if collect_mastery:
            state_ok = (pos < length) & (pos >= new_from)
            states.append(m[state_ok].cpu())
            rows, cols = state_ok.nonzero(as_tuple=True)
            where.append(torch.stack([rows.cpu() + lo, cols.cpu()], dim=1))
    out = (torch.cat(probs).numpy(), torch.cat(labels).numpy())
    if collect_mastery:
        out += (torch.cat(states).numpy(), torch.cat(where).numpy())
    return out


def train_loss(model: GlassKT, w: Windows, idx, device) -> torch.Tensor:
    hist, q_next, d_next, y_next = _batch(w, idx, device)
    logits = model.step_logits(hist, q_next, d_next)
    pos = torch.arange(logits.shape[1], device=device)[None, :]
    ok = pos + 1 < hist.lengths[:, None]
    return F.binary_cross_entropy_with_logits(logits[ok], y_next[ok].float())


def fit(model: GlassKT, train: Windows, val: Windows, device, lr: float = 1e-3, batch_size: int = 64,
        max_epochs: int = 50, patience: int = 5, seed: int = SEED, log=print) -> dict:
    """Adam on next-step BCE, early stopping on validation AUC. Restores the best weights."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    best_auc, best_state, best_epoch, wait, epochs_run = -1.0, None, 0, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(len(train), generator=gen).numpy()
        losses = []
        for lo in range(0, len(order), batch_size):
            loss = train_loss(model, train, order[lo:lo + batch_size], device)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        p, y = predict_windows(model, val, device)
        val_auc = float(roc_auc_score(y, p))
        epochs_run = epoch
        extra = (f"  beta {model.beta.item():.3f}  decay {np.round(model.decay_rates().mean(1).tolist(), 3).tolist()}"
                 if hasattr(model, "decay_rates") else "")
        log(f"epoch {epoch:2d}  loss {np.mean(losses):.4f}  val auc {val_auc:.4f}{extra}")
        if val_auc > best_auc + 1e-6:
            best_auc, best_state, best_epoch, wait = val_auc, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return {"best_epoch": best_epoch, "epochs_run": epochs_run, "val_auc": best_auc}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def git_info() -> dict:
    def run(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True, cwd=Path(__file__).resolve().parent).stdout.strip()
    try:
        return {"sha": run("rev-parse", "HEAD") or None, "dirty": bool(run("status", "--porcelain"))}
    except OSError:
        return {"sha": None, "dirty": None}


def _upsert(path: Path, rows: list[dict], key: list[str]) -> None:
    """Write `rows` to a CSV, replacing existing rows that share the same `key` values."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        mask = old[key].astype(str).agg("|".join, axis=1).isin(set(new[key].astype(str).agg("|".join, axis=1)))
        new = pd.concat([old[~mask], new], ignore_index=True)
    new.to_csv(path, index=False)


def run_fold(csv_path, folds_path, fold: int, head: str = "structured", lr: float = 1e-3, hidden: int = 64,
             dropout: float = 0.2, theta_init: float = 0.1, seed: int = SEED, out="artifacts/glasskt_weights.pt",
             config_path=None, results_dir="results", max_epochs: int = 50, patience: int = 5, batch_size: int = 64,
             heads: int = 4, layers: int = 2, max_len: int = MAX_LEN, stride: int = STRIDE, recency: bool = False,
             log=print) -> dict:
    folds = json.loads(Path(folds_path).read_text())["folds"]
    if not 0 <= fold < len(folds):
        raise ValueError(f"fold must be in 0..{len(folds) - 1}")
    val_fold = (fold + 1) % len(folds)
    train_ids = [s for k, f in enumerate(folds) if k not in (fold, val_fold) for s in f]

    git = git_info()  # before this run writes anything, so "dirty" means the code, not our outputs
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    windows = {name: make_windows(load_sequences(csv_path, ids), max_len, stride)
               for name, ids in (("train", train_ids), ("val", folds[val_fold]), ("test", folds[fold]))}
    log(f"fold {fold} head {head} device {device}: "
        + ", ".join(f"{k} {len(v)} windows" for k, v in windows.items()))

    model = GlassKT(N_CONCEPTS, hidden, heads, layers, dropout, theta_init, head=head, recency=recency).to(device)
    t0 = time.time()
    fit_info = fit(model, windows["train"], windows["val"], device, lr, batch_size, max_epochs, patience, seed, log)
    train_seconds = time.time() - t0

    # ---- test fold ----
    p, y, states, where = predict_windows(model, windows["test"], device, collect_mastery=True)
    metrics = classification_metrics(p, y)
    decay = model.decay_rates().cpu().numpy()
    theta_raw = torch.stack([b.attn.theta for b in model.blocks]).detach().cpu().numpy()
    beta = float(model.beta.item())
    log(f"test: " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in metrics.items()))
    log(f"learned decay softplus(theta) per layer/head: {np.round(decay, 4).tolist()}   beta: {beta:.4f}")

    out = Path(out)
    save_weights(model, out)
    config_path = Path(config_path) if config_path else out.parent / "config.json"
    config = {
        "model": model.config(),
        "num_concepts": N_CONCEPTS,
        "train": {"fold": fold, "val_fold": val_fold, "lr": lr, "batch_size": batch_size, "max_epochs": max_epochs,
                  "patience": patience, "seed": seed, "max_len": max_len, "stride": stride, "device": str(device)},
        "qmatrix_sha256": qmatrix_sha256(),
        "git": git,
        "data": {"csv": str(csv_path), "folds": str(folds_path)},
        "learned": {"decay_softplus_theta": decay.tolist(), "theta_raw": theta_raw.tolist(), "beta": beta},
        "result": {**fit_info, **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
                   "train_seconds": round(train_seconds, 1)},
    }
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8")

    results = Path(results_dir)
    row = {"fold": fold, "head": head, "seed": seed, **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
           "best_epoch": fit_info["best_epoch"], "epochs_run": fit_info["epochs_run"], "val_auc": round(fit_info["val_auc"], 6),
           "train_seconds": round(train_seconds, 1), "beta": round(beta, 4),
           "decay": json.dumps(np.round(decay, 4).tolist()), "hidden": hidden, "lr": lr, "dropout": dropout, "theta_init": theta_init}
    _upsert(results / "glasskt_train.csv", [row], ["fold", "head", "seed"])

    validity = None
    if head == "structured":  # the free head's mastery output gets no training signal
        true = load_true_mastery(csv_path, folds[fold])
        tw = windows["test"]
        true_pts = np.stack([true[int(tw.student[i])][tw.start[i] + j] for i, j in where])
        validity = mastery_validity(states, true_pts)
        for r in validity:
            r.update({"fold": fold, "head": head, "seed": seed, "ece": round(metrics["ece"], 6) if r["scope"] == "pooled" else ""})
        _upsert(results / "glasskt_mastery_validity.csv", validity, ["fold", "head", "seed", "scope"])
        pooled = validity[0]
        worst = min(validity[1:], key=lambda r: r["spearman"])
        log(f"mastery validity (test fold): pooled spearman {pooled['spearman']:.4f} pearson {pooled['pearson']:.4f}; "
            f"worst concept {worst['scope']} spearman {worst['spearman']:.4f}")
    return {"metrics": metrics, "validity": validity, "train_seconds": train_seconds, "decay": decay, "beta": beta,
            "fit": fit_info, "weights": out, "config": config_path}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train GlassKT on one fold of the synthetic students.")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--head", choices=["structured", "free"], default="structured")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--theta_init", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default="artifacts/glasskt_weights.pt")
    ap.add_argument("--config", default=None, help="default: config.json next to --out")
    ap.add_argument("--data", default="data/synth_15c.csv")
    ap.add_argument("--folds", default="data/folds.json")
    ap.add_argument("--results", default="results")
    ap.add_argument("--epochs", type=int, default=50, help="maximum epochs")
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max_len", type=int, default=MAX_LEN, help="window length in verified steps (the default is the contract's 50)")
    ap.add_argument("--stride", type=int, default=STRIDE)
    ap.add_argument("--recency", action="store_true", help="recency-aware mastery head (default off)")
    a = ap.parse_args(argv)
    run_fold(a.data, a.folds, a.fold, a.head, a.lr, a.hidden, a.dropout, a.theta_init, a.seed, a.out, a.config,
             a.results, a.epochs, a.patience, a.batch, max_len=a.max_len, stride=a.stride, recency=a.recency)


if __name__ == "__main__":
    main()

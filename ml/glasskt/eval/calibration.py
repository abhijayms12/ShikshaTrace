"""Mastery calibration by evidence: does the model beat a student-mean predictor at any evidence level?

    python eval/calibration.py [--fold 0] [--out results/mastery_calibration_fold0.md]

For every verified step of test fold 0 and every concept, the evidence is the engine's `concept_evidence`
(verified attempts on that concept in the 50-step history, including this step), bucketed 0, 1, 2, 3+.
Per bucket and per concept, three predictors of the true mastery after the step are compared by RMSE:

  model          the engine's mastery vector (what the dashboard shows)
  student mean   the mean of the TRUE mastery vector, the same value for all 15 concepts: an oracle
                 student-level predictor that knows each student's average level
  model mean     the mean of the model's own vector: the model's student level with no per-concept signal

The model beats the student mean where `model < student mean`. Evaluation only: it reads `true_mastery`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import attribution_diag as diag  # noqa: E402

from glasskt import GlassKTEngine  # noqa: E402
from glasskt.constants import N_CONCEPTS  # noqa: E402
from glasskt.synth import CHAPTERS  # noqa: E402

BUCKETS = (0, 1, 2, 3)
LABELS = ("0", "1", "2", "3+")


def rmse(err: np.ndarray) -> float | None:
    return float(np.sqrt(np.mean(err**2))) if err.size else None


def calibration(pred: np.ndarray, true: np.ndarray, evidence: np.ndarray) -> dict:
    """All RMSEs by evidence bucket (overall and per concept). Arrays are (steps, 15)."""
    student_mean = np.repeat(true.mean(1, keepdims=True), N_CONCEPTS, axis=1)
    model_mean = np.repeat(pred.mean(1, keepdims=True), N_CONCEPTS, axis=1)
    bucket = np.minimum(evidence, BUCKETS[-1])
    predictors = {"model": pred, "student_mean": student_mean, "model_mean": model_mean}
    overall, per_concept = [], []
    openers = np.zeros(N_CONCEPTS, dtype=bool)
    openers[[chapter[0] for chapter in CHAPTERS]] = True  # the first concept of each chapter is practised far more than the rest
    masks = [(LABELS[b], bucket == b) for b in BUCKETS] + [("3+ without chapter openers", (bucket == BUCKETS[-1]) & ~openers[None, :])]
    for label, mask in masks:
        row = {"bucket": label, "n_pairs": int(mask.sum()), "bias": float((pred - true)[mask].mean()) if mask.any() else None}
        row.update({name: rmse((p - true)[mask]) for name, p in predictors.items()})
        overall.append(row)
    for c in range(N_CONCEPTS):
        cells = []
        for b in BUCKETS:
            mask = bucket[:, c] == b
            cell = {"n": int(mask.sum())}
            cell.update({name: rmse((p[:, c] - true[:, c])[mask]) for name, p in predictors.items()})
            cells.append(cell)
        per_concept.append(cells)
    return {"overall": overall, "per_concept": per_concept}


def beats(cal: dict) -> dict:
    """Evidence buckets where the model beats the student mean (overall), and the per-concept cell wins."""
    buckets = [r["bucket"] for r in cal["overall"][:len(BUCKETS)] if r["model"] is not None and r["student_mean"] is not None and r["model"] < r["student_mean"]]
    cells = [(c, LABELS[b]) for c, row in enumerate(cal["per_concept"]) for b, cell in enumerate(row)
             if cell["model"] is not None and cell["model"] < cell["student_mean"]]
    total = sum(1 for row in cal["per_concept"] for cell in row if cell["model"] is not None)
    return {"buckets": buckets, "cells": cells, "n_cells": total}


def build_report(cal: dict, info: dict) -> str:
    fmt = diag.fmt
    out = ["# Mastery calibration by evidence, test fold 0", "",
           f"{info['n_steps']} verified steps x 15 concepts = {info['n_steps'] * N_CONCEPTS} (step, concept) pairs. Evidence is the engine's "
           "`concept_evidence` (verified attempts on the concept in the 50-step history, this step included). RMSE is against the true "
           "mastery after the step. `student mean` is an oracle that knows each student's average true mastery; `model mean` is the "
           "model's own average level for every concept, so the gap between `model` and `model mean` is what the per-concept signal adds.", "",
           "## By evidence level, all concepts", ""]
    rows = [[r["bucket"], r["n_pairs"], r["bias"], r["model"], r["student_mean"], r["model_mean"],
             "yes" if r["model"] is not None and r["model"] < r["student_mean"] else "no"] for r in cal["overall"]]
    out += [diag.table(["evidence", "pairs", "mean error (pred - true)", "model RMSE", "student-mean RMSE", "model-mean RMSE", "model beats student mean"], rows), ""]
    out += ["## By concept and evidence level (model RMSE / student-mean RMSE, pairs)", ""]
    rows = []
    for c, cells in enumerate(cal["per_concept"]):
        rows.append([c] + [f"{fmt(x['model'], 3)} / {fmt(x['student_mean'], 3)} ({x['n']})" for x in cells])
    out += [diag.table(["concept"] + [f"evidence {label}" for label in LABELS], rows), ""]
    b = beats(cal)
    extra = cal["overall"][len(BUCKETS)]
    extra_wins = extra["model"] is not None and extra["model"] < extra["student_mean"]
    out += ["## Verdict", "",
            (f"The model beats the student-mean predictor overall at evidence level(s): {', '.join(b['buckets'])}." if b["buckets"]
             else "The model does not beat the student-mean predictor at any evidence level (overall)."),
            f"Excluding the chapter-opening concepts (0, 5, 10), which carry most of the 3+ pairs, at 3+ the model "
            f"{'still beats' if extra_wins else 'does not beat'} it ({fmt(extra['model'], 3)} against {fmt(extra['student_mean'], 3)}).",
            f"By concept and level it wins {len(b['cells'])} of {b['n_cells']} cells"
            + (": " + ", ".join(f"concept {c} at {lvl}" for c, lvl in b["cells"]) + "." if b["cells"] else "."), ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--data", default="data/synth_15c.csv")
    ap.add_argument("--folds", default="data/folds.json")
    ap.add_argument("--config", default="artifacts/config.json")
    ap.add_argument("--out", default="results/mastery_calibration_fold0.md")
    args = ap.parse_args(argv)

    config_path = Path(args.config)
    folds = json.loads(Path(args.folds).read_text(encoding="utf-8"))["folds"]
    df = pd.read_csv(args.data, usecols=diag.COLUMNS)
    engine = GlassKTEngine(weights_path=config_path.with_name("glasskt_weights.pt"))
    _, steps, _ = diag.collect(engine, df, set(folds[args.fold]))
    pred = np.array([s["pred"] for s in steps])
    true = np.array([s["true"] for s in steps])
    evidence = np.array([s["evidence"] for s in steps])
    cal = calibration(pred, true, evidence)
    report = build_report(cal, {"n_steps": len(steps)})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

"""How well does the engine's bottleneck recover the generator's true bottleneck on wrong answers?

    python eval/bottleneck_recovery.py [--fold 0] [--out results/bottleneck_recovery_fold0.csv]

Chooses the margin rule's `delta` on the VALIDATION fold over a fixed grid, then reports every rule
on the TEST fold and saves the chosen delta into artifacts/config.json. Evaluation only: it reads
`true_bottleneck` from the synthetic CSV, which training never sees.

Events are the wrong answers (`correct == 0`) of the fold's students, each scored with the mastery
the engine returns for that step (history replayed as in production). The true label is either the
asked concept ("asked") or another concept ("prereq"). Metrics:

  top1                 predicted id == true id, over all events
  balanced_acc         mean of recall on the asked class and on the prereq class (class level)
  prereq_recall        of the true-prereq events, the share predicted as a prereq (any id)
  prereq_precision     of the predicted-prereq events, the share whose truth is a prereq (any id)
  exact_prereq_acc     of the true-prereq events, the share where the predicted id is the true id
  selection_score      mean of the asked-class recall and exact_prereq_acc: balanced accuracy where a
                       prerequisite only counts when its identity is right. delta maximises this on
                       validation; ties go to the smaller delta.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from glasskt import GlassKTEngine
from glasskt.constants import SEED
from glasskt.inference import margin_attribution

GRID = (0.0, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2)
N_RANDOM_DRAWS = 200
FIELDS = ["split", "rule", "delta", "n_events", "top1", "balanced_acc", "prereq_recall", "prereq_precision",
          "exact_prereq_acc", "selection_score", "chosen"]


def collect_events(engine: GlassKTEngine, df: pd.DataFrame, students: set[int]) -> list[dict]:
    """Replay each student through the engine; one event per wrong answer."""
    events = []
    for sid, rows in df[df.student_id.isin(students)].groupby("student_id", sort=True):
        history = []
        for r in rows.itertuples():
            required = json.loads(r.required_concept_ids) if isinstance(r.required_concept_ids, str) else list(r.required_concept_ids)
            step = {"concept_id": int(r.concept_id), "required_concept_ids": required, "correct": int(r.correct),
                    "difficulty": float(r.difficulty_logged)}
            if r.correct == -1:
                continue  # leaves everything unchanged
            out = engine.update_and_diagnose(history, step)
            history = out["history"]
            if r.correct == 0:
                events.append({"asked": step["concept_id"], "truth": int(r.true_bottleneck),
                               "candidates": engine.candidates(step), "mastery": out["mastery_vector"]})
    return events


def predict(rule: str, event: dict, delta: float, rng: np.random.Generator) -> int:
    m, asked, cands = event["mastery"], event["asked"], event["candidates"]
    if rule == "margin":
        return margin_attribution(m, asked, cands, delta)[0]
    if rule == "always_asked":
        return asked
    if rule == "lowest_mastery":
        return min(cands, key=lambda c: m[c])
    if rule == "random_candidate":
        return int(cands[rng.integers(len(cands))])
    raise ValueError(rule)


def metrics(events: list[dict], preds: list[int]) -> dict:
    truth = np.array([e["truth"] for e in events])
    asked = np.array([e["asked"] for e in events])
    pred = np.array(preds)
    true_prereq, pred_prereq = truth != asked, pred != asked
    asked_recall = float((~pred_prereq)[~true_prereq].mean())
    prereq_recall = float(pred_prereq[true_prereq].mean())
    exact = float((pred == truth)[true_prereq].mean())
    return {
        "n_events": len(events),
        "top1": float((pred == truth).mean()),
        "balanced_acc": (asked_recall + prereq_recall) / 2,
        "prereq_recall": prereq_recall,
        "prereq_precision": float(true_prereq[pred_prereq].mean()) if pred_prereq.any() else 0.0,
        "exact_prereq_acc": exact,
        "selection_score": (asked_recall + exact) / 2,
    }


def evaluate(rule: str, events: list[dict], delta: float = 0.0) -> dict:
    if rule != "random_candidate":
        return metrics(events, [predict(rule, e, delta, None) for e in events])
    rng = np.random.default_rng(SEED)  # average of many seeded draws, so the number is stable
    draws = [metrics(events, [predict(rule, e, delta, rng) for e in events]) for _ in range(N_RANDOM_DRAWS)]
    return {**{k: float(np.mean([d[k] for d in draws])) for k in draws[0]}, "n_events": len(events)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--data", default="data/synth_15c.csv")
    ap.add_argument("--folds", default="data/folds.json")
    ap.add_argument("--config", default="artifacts/config.json")
    ap.add_argument("--out", default="results/bottleneck_recovery_fold0.csv")
    args = ap.parse_args(argv)

    config_path = Path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    folds = json.loads(Path(args.folds).read_text(encoding="utf-8"))["folds"]
    test_fold, val_fold = args.fold, (args.fold + 1) % len(folds)
    assert config["train"]["fold"] == test_fold and config["train"]["val_fold"] == val_fold, "config.json is for another fold"

    engine = GlassKTEngine(weights_path=config_path.with_name("glasskt_weights.pt"))
    df = pd.read_csv(args.data, usecols=["student_id", "concept_id", "required_concept_ids", "correct",
                                         "difficulty_logged", "true_bottleneck"])
    val = collect_events(engine, df, set(folds[val_fold]))
    test = collect_events(engine, df, set(folds[test_fold]))

    rows, val_scores = [], {}
    for delta in GRID:
        m = evaluate("margin", val, delta)
        val_scores[delta] = m["selection_score"]
        rows.append({"split": f"val{val_fold}", "rule": "margin", "delta": delta, **m, "chosen": ""})
    chosen = max(GRID, key=lambda d: (val_scores[d], -d))  # best score, ties to the smaller delta
    for r in rows:
        r["chosen"] = int(r["delta"] == chosen)

    for label, rule, delta in (("margin", "margin", chosen), ("margin_delta0", "margin", 0.0),
                               ("always_asked", "always_asked", None), ("lowest_mastery", "lowest_mastery", None),
                               ("random_candidate", "random_candidate", None)):
        rows.append({"split": f"test{test_fold}", "rule": label, "delta": "" if delta is None else delta,
                     **evaluate(rule, test, delta or 0.0), "chosen": ""})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{v:.4f}" if isinstance(v, float) and k not in ("delta",) else v) for k, v in r.items()})

    config["attribution"] = {"rule": "margin", "delta": chosen, "grid": list(GRID), "selected_on": f"validation fold {val_fold}",
                             "objective": "mean of asked-class recall and exact-prerequisite accuracy"}
    config_path.write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8")

    print(f"validation fold {val_fold}: {len(val)} wrong answers; test fold {test_fold}: {len(test)}")
    print(f"{'split':<7}{'rule':<18}{'delta':>6}{'top1':>8}{'bal.acc':>9}{'recall':>8}{'prec.':>8}{'exact':>8}{'select':>8}")
    for r in rows:
        d = f"{r['delta']:.2f}" if r["delta"] != "" else ""
        mark = " <- chosen" if r["chosen"] == 1 else ""
        print(f"{r['split']:<7}{r['rule']:<18}{d:>6}{r['top1']:>8.4f}{r['balanced_acc']:>9.4f}{r['prereq_recall']:>8.4f}"
              f"{r['prereq_precision']:>8.4f}{r['exact_prereq_acc']:>8.4f}{r['selection_score']:>8.4f}{mark}")
    print(f"chosen delta: {chosen} (saved to {config_path})")


if __name__ == "__main__":
    main()

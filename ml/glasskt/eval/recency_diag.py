"""Does forgetting explain the flat attribution curve, and does a recency-aware mastery head help?

    python eval/recency_diag.py [--out results/recency_diag.md]

Test fold 0 on two datasets: "L=50" (the default data, 30 to 80 rows per student, window 50) and "L=200"
(the sweep data, 200 rows per student, window 200). Evaluation only: it reads `true_mastery` and
`true_bottleneck`. Nothing here changes a default or a committed weight; models it trains (the recency head,
and a baseline on forgetting-free data) go to results/tmp/ and are not committed. Sections:

  1  a recency heuristic (blame the candidate not practised for the longest) against the model's rules
  2  the fair student-mean baseline (the student's own Laplace-smoothed accuracy for every concept)
  3  forgetting ablation: L=200 regenerated with forgetting off, GlassKT retrained
  4  the recency-aware mastery head (`--recency`, default off), trained at both lengths

Events are wrong answers with a known latent state before the answer (see attribution_diag.py).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import attribution_diag as diag  # noqa: E402  (events, ranking, estimators)
import bottleneck_recovery as rec  # noqa: E402  (rules, metrics, the gated grid)

from glasskt import GlassKTEngine  # noqa: E402
from glasskt.constants import N_CONCEPTS  # noqa: E402
from glasskt.model import RECENCY_CAP  # noqa: E402
from glasskt.qmatrix import load_qmatrix  # noqa: E402
from glasskt.synth import SynthConfig, generate, write_csv, write_folds  # noqa: E402
from glasskt.train import run_fold  # noqa: E402

MAX_WINDOW = 200


# ---- the recency heuristic -------------------------------------------------------------------------------
def depth_map(event: dict, qm) -> dict[int, int]:
    """Depth of every candidate: 0 for the asked and required concepts, else the shortest prerequisite level."""
    seeds = list(dict.fromkeys([event["asked"], *event["required"]]))
    depth = {c: 0 for c in seeds}
    for s in seeds:
        for p, level in qm.prereq_depths(s).items():
            depth[p] = min(depth.get(p, level), level) if p not in seeds else 0
    return depth


def recency_pick(event: dict, qm) -> int:
    """The candidate with the largest steps since last practice (never practised = infinity; asked and required
    concepts count from before this attempt). Ties go to the deeper prerequisite, then the lower id."""
    depth, gap = depth_map(event, qm), event["gap_before"]
    return int(max(event["candidates"], key=lambda c: (gap[c], depth.get(c, 0), -c)))


def recency_proxy(event: dict) -> np.ndarray:
    """A mastery-like score for ranking: the more recently practised the higher (-log1p(gap), never = the cap)."""
    return -np.log1p(np.minimum(np.asarray(event["gap_before"], dtype=float), RECENCY_CAP))


# ---- scoring one model on one dataset -----------------------------------------------------------------------
def rmse_rows(events: list[dict], key: str = "mastery") -> dict:
    after = np.array([e["true_after"] for e in events])
    pred = np.array([e[key] for e in events])
    fair = np.array([[e["fair_acc"]] * N_CONCEPTS for e in events])
    level = np.repeat(after.mean(1, keepdims=True), N_CONCEPTS, axis=1)
    f = lambda p: float(np.sqrt(np.mean((p - after) ** 2)))  # noqa: E731
    return {"model": f(pred), "fair_student_mean": f(fair), "oracle_student_mean": f(level), "constant_0.5": f(np.full_like(after, 0.5))}


def select_gate(val: list[dict]) -> dict | None:
    grid = []
    for delta in rec.GRID_DELTA:
        for k in rec.GRID_MIN_ATTEMPTS:
            m = rec.evaluate("gated", val, delta, k)
            grid.append({"delta": delta, "min_attempts": k, **m})
    return rec.select_setting(grid)


def score(test: list[dict], val: list[dict] | None, qm) -> dict:
    """Everything reported for one (dataset, model): recovery rules, rankings, RMSEs."""
    out = {"n_events": len(test)}
    sids = np.array([e["student"] for e in test])
    after = np.array([e["true_after"] for e in test])
    out["margin"] = rec.evaluate("margin", test, 0.0)
    best = select_gate(val) if val else None
    out["gate"] = best
    out["gated"] = rec.evaluate("gated", test, best["delta"], best["min_attempts"]) if best else rec.evaluate("always_asked", test)
    out["always_asked"] = rec.evaluate("always_asked", test)
    out["random"] = rec.evaluate("random_candidate", test)
    out["recency"] = rec.metrics(test, [recency_pick(e, qm) for e in test])
    out["random_exact_expected"] = diag.stratum_row("all", test)["random_exact"]
    out["spearman"] = diag.ranking_summary(sids, np.array([e["mastery"] for e in test]), after)["student_mean"]
    out["spearman_bkt"] = diag.ranking_summary(sids, np.array([e["bkt"] for e in test]), after)["student_mean"]
    out["spearman_recency"] = diag.ranking_summary(sids, np.array([recency_proxy(e) for e in test]), after)["student_mean"]
    out["bkt"] = rec.metrics(test, [rec.predict("margin", {**e, "mastery": e["bkt"]}, 0.0, None) for e in test])
    out["rmse"] = rmse_rows(test)
    return out


# ---- data, training and event caching -------------------------------------------------------------------------
def ensure_recency(d: Path, csv: Path, folds: Path, max_len: int, epochs: int, force: bool) -> Path:
    weights = d / "glasskt_weights.pt"
    if force or not weights.exists():
        run_fold(csv, folds, 0, out=weights, results_dir=d, max_epochs=epochs, max_len=max_len, recency=True, log=lambda *a: None)
    return weights


def ensure_forgetting_off(d: Path, n: int, epochs: int, force: bool, length: int = 200) -> tuple[Path, Path]:
    csv, folds, weights = d / "synth_15c.csv", d / "folds.json", d / "glasskt_weights.pt"
    if force or not csv.exists():
        result = generate(n, 42, load_qmatrix(), SynthConfig(len_min=length, len_max=length, forget=1.0))
        write_csv(result.rows, csv)
        write_folds(result.groups, 42, folds)
    if force or not weights.exists():
        run_fold(csv, folds, 0, out=weights, results_dir=d, max_epochs=epochs, max_len=min(length, MAX_WINDOW), log=lambda *a: None)
    return csv, folds


def events_for(cache: Path, name: str, split: str, weights: Path, window: int, csv: Path, folds: Path, force: bool) -> list[dict]:
    """Wrong-answer events of the `test` (fold 0) or `val` (fold 1) students, cached because the replay is slow."""
    path = cache / f"{name}_{split}.pkl"
    if path.exists() and not force:
        return pickle.loads(path.read_bytes())
    fold_ids = json.loads(folds.read_text())["folds"]
    ids = set(fold_ids[0] if split == "test" else fold_ids[1])
    df = pd.read_csv(csv, usecols=diag.COLUMNS)
    events, _, _ = diag.collect(GlassKTEngine(weights_path=weights, window=window), df, ids)
    cache.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(events))
    return events


# ---- report -------------------------------------------------------------------------------------------------------
def rule_row(label: str, m: dict) -> list:
    return [label, m["top1"], m["exact_prereq_acc"], m["balanced_acc"], m["prereq_precision"], m["prereq_recall"]]


RULE_HEADER = ["rule", "top-1", "exact prereq", "balanced acc", "prereq precision", "prereq recall"]


def gate_label(res: dict) -> str:
    g = res["gate"]
    return f"gated (delta {g['delta']:g}, min attempts {g['min_attempts']}; selected on validation)" if g else "gated (none qualifies: always asked)"


def build_report(r: dict, conclusion: str) -> str:
    t = diag.table
    out = ["# Recency diagnostics, test fold 0", "",
           "Two datasets: L=50 is the default data (30 to 80 rows per student, window 50, the committed weights); L=200 is the sweep data "
           "(200 rows per student, window 200, `max_len` 200). The recency head and the forgetting-free baseline are trained here "
           "(results/tmp, not committed). Events are wrong answers with a known latent state before the answer. "
           "The recency heuristic blames the candidate with the most verified steps since it was last required (never practised = infinity; "
           "the gap is measured before the current attempt; ties go to the deeper prerequisite, then the lower id).", ""]

    out += ["## 1. Recency heuristic against the model's rules", ""]
    for ds in ("L=50", "L=200"):
        base = r[(ds, "baseline")]
        rows = [rule_row("recency heuristic", base["recency"]), rule_row("margin, delta 0 (GlassKT)", base["margin"]),
                rule_row(gate_label(base) + " (GlassKT)", base["gated"]), rule_row("always asked", base["always_asked"]),
                rule_row("random candidate", base["random"])]
        out += [f"### {ds} ({base['n_events']} events)", "", t(RULE_HEADER, rows), ""]

    out += ["## 2. Fair student-mean baseline", "",
            "RMSE against the true mastery after the step. `fair student mean` predicts, for every concept, the student's own "
            "Laplace-smoothed verified accuracy so far (the same number for all concepts, no oracle). `oracle student mean` knows each "
            "student's average true mastery. `constant 0.5` is the cold-start prior.", ""]
    rows = []
    for ds in ("L=50", "L=200"):
        for name, label in (("baseline", "GlassKT"), ("recency", "GlassKT with recency head")):
            x = r[(ds, name)]["rmse"]
            rows.append([ds, label, x["model"], x["fair_student_mean"], x["oracle_student_mean"], x["constant_0.5"],
                         "yes" if x["model"] < x["fair_student_mean"] else "no"])
    out += [t(["data", "model", "model RMSE", "fair student mean", "oracle student mean", "constant 0.5", "beats the fair mean"], rows), ""]

    out += ["## 3. Forgetting ablation (L=200)", "",
            "The same L=200 data regenerated with forgetting off (`synth --no-forgetting`: latent mastery does not decay when a concept is not practised), "
            "GlassKT retrained with `max_len` 200. Within-student Spearman is against the true mastery after the step; for the recency heuristic the "
            "ranking score is -log1p(gap). Random exact is the expectation for a random candidate.", ""]
    rows = []
    for label, key in (("forgetting on (default)", ("L=200", "baseline")), ("forgetting off", ("L=200 no forgetting", "baseline"))):
        x = r[key]
        rand = x["random_exact_expected"]
        for est, sp, m in (("GlassKT", x["spearman"], x["margin"]), ("BKT", x["spearman_bkt"], x["bkt"]), ("recency heuristic", x["spearman_recency"], x["recency"])):
            rows.append([label, est, x["n_events"], sp, m["exact_prereq_acc"], rand, m["balanced_acc"], x["auc"] if est == "GlassKT" else None])
    out += [t(["forgetting", "estimator", "events", "within-student Spearman", "exact prereq", "random exact", "balanced acc", "GlassKT test AUC"], rows), ""]

    out += ["## 4. Recency-aware mastery head", "",
            "`m_c = sigmoid(W h + a_c log1p(gap_c) + b_c)`, a_c and b_c learned per concept (zeros at the start), gap_c = steps since concept c was "
            "last practised within the window (cap 500; never = 500), computed by the model from the history. Model flag `--recency`, default off. "
            "Trained with forgetting on at both lengths; the baseline is the existing model of that dataset.", ""]
    for ds in ("L=50", "L=200"):
        rows = []
        for name, label in (("baseline", "GlassKT (current)"), ("recency", "GlassKT + recency head")):
            x = r[(ds, name)]
            rows.append([label, x["auc"], x["spearman"], x["rmse"]["model"], x["rmse"]["fair_student_mean"], x["rmse"]["oracle_student_mean"]])
        out += [f"### {ds}: model quality", "", t(["model", "test AUC", "within-student Spearman", "mastery RMSE", "fair student-mean RMSE", "oracle student-mean RMSE"], rows), ""]
        rc, base = r[(ds, "recency")], r[(ds, "baseline")]
        rows = [rule_row("recency head, margin delta 0", rc["margin"]), rule_row(gate_label(rc) + " (recency head)", rc["gated"]),
                rule_row("current model, margin delta 0", base["margin"]), rule_row(gate_label(base) + " (current model)", base["gated"]),
                rule_row("recency heuristic", base["recency"]), rule_row("random candidate", base["random"])]
        out += [f"### {ds}: recovery", "", t(RULE_HEADER, rows), ""]

    out += ["## Conclusion", "", conclusion.strip() or "(no conclusion file)", ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data/synth_15c.csv", help="default (L=50) data")
    ap.add_argument("--folds", default="data/folds.json")
    ap.add_argument("--config", default="artifacts/config.json", help="the committed model, whose weights sit beside it")
    ap.add_argument("--sweep-dir", default="results/tmp/sweep", help="holds L200/ (data and weights from `make sweep`)")
    ap.add_argument("--recency-dir", default="results/tmp/recency")
    ap.add_argument("--forget-dir", default="results/tmp/forget_off")
    ap.add_argument("--results", default="results", help="directory of the committed glasskt_train.csv (the L=50 AUC)")
    ap.add_argument("--n", type=int, default=1000, help="students when regenerating the forgetting-free data")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--conclusion", default="results/recency_conclusion.txt")
    ap.add_argument("--out", default="results/recency_diag.md")
    ap.add_argument("--force", action="store_true", help="retrain and replay everything")
    args = ap.parse_args(argv)

    qm = load_qmatrix()
    sweep, rdir, fdir = Path(args.sweep_dir) / "L200", Path(args.recency_dir), Path(args.forget_dir) / "L200"
    cache = rdir / "cache"
    data = {"L=50": dict(csv=Path(args.data), folds=Path(args.folds), window=50, base=Path(args.config).with_name("glasskt_weights.pt"),
                         base_dir=Path(args.results), rec_dir=rdir / "L50", max_len=50),
            "L=200": dict(csv=sweep / "synth_15c.csv", folds=sweep / "folds.json", window=MAX_WINDOW, base=sweep / "glasskt_weights.pt",
                          base_dir=sweep, rec_dir=rdir / "L200", max_len=MAX_WINDOW)}
    results = {}
    for ds, d in data.items():
        rec_w = ensure_recency(d["rec_dir"], d["csv"], d["folds"], d["max_len"], args.epochs, args.force)
        for name, weights, wdir in (("baseline", d["base"], d["base_dir"]), ("recency", rec_w, d["rec_dir"])):
            key = f"{ds.replace('=', '')}_{name}"
            test = events_for(cache, key, "test", weights, d["window"], d["csv"], d["folds"], args.force)
            val = events_for(cache, key, "val", weights, d["window"], d["csv"], d["folds"], args.force)
            results[(ds, name)] = {**score(test, val, qm), "auc": diag.read_auc(wdir)}
            print(f"{ds} {name}: {len(test)} events, exact prereq margin {results[(ds, name)]['margin']['exact_prereq_acc']:.3f}", flush=True)

    csv, folds = ensure_forgetting_off(fdir, args.n, args.epochs, args.force)
    test = events_for(cache, "L200_noforget_baseline", "test", fdir / "glasskt_weights.pt", MAX_WINDOW, csv, folds, args.force)
    results[("L=200 no forgetting", "baseline")] = {**score(test, None, qm), "auc": diag.read_auc(fdir)}

    conclusion_path = Path(args.conclusion)
    report = build_report(results, conclusion_path.read_text(encoding="utf-8") if conclusion_path.exists() else "")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

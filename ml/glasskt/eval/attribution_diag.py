"""Why is bottleneck recovery weak? Diagnostics on test fold 0, wrong answers only.

    python eval/attribution_diag.py [--fold 0] [--out results/attribution_diag_fold0.md]

Evaluation only; it reads `true_mastery` and `true_bottleneck` from the synthetic CSV, which training
never sees. Nothing here changes an engine default. Sections:

  1  within-student ranking of predicted vs true mastery (Spearman over the 15 concepts per step)
  2  margin-rule recovery (delta 0) by stratum, with the random-candidate baseline in each
  3  noise floor: true mastery + N(0, sigma) fed to the same rule, against our model's RMSE
  4  alternative estimators under the same rule: Laplace-smoothed accuracy and BKT, full history
  5  window variant: a model trained with max_len 200 (`make train-w200` first) read with a 200 window

Events are the wrong answers (`correct == 0`) of the fold's students that have a known latent state
just before the answer (the generator logs the state after each step, so a first-ever answer has none
and is left out). The true bottleneck is "asked" (the asked concept) or "prereq" (another concept).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bottleneck_recovery import metrics as recovery_metrics  # noqa: E402  (sibling script)
from bottleneck_recovery import predict  # noqa: E402

from glasskt import GlassKTEngine  # noqa: E402
from glasskt.constants import N_CONCEPTS, SEED  # noqa: E402
from glasskt.qmatrix import qmatrix_sha256  # noqa: E402
from glasskt.synth import CHAPTER_NAMES, CHAPTERS, GROUPS  # noqa: E402

SIGMAS = (0.0, 0.02, 0.05, 0.1, 0.15, 0.2)
EXTRA_SIGMAS = (0.3, 0.4)  # beyond the requested grid, so the model can be placed on the curve
BKT = {"p_init": 0.3, "p_learn": 0.1, "p_slip": 0.1, "p_guess": 0.2}
CHAPTER_OF = {c: i for i, chapter in enumerate(CHAPTERS) for c in chapter}
COLUMNS = ["student_id", "group", "concept_id", "required_concept_ids", "correct", "difficulty_logged",
           "true_bottleneck", "true_mastery"]


def parse_list(x) -> list:
    return json.loads(x) if isinstance(x, str) else list(x)


# ---- estimators -------------------------------------------------------------------------------------
def bkt_update(p_known: float, correct: bool, params: dict = BKT) -> float:
    """One BKT step: posterior of "known" given the answer, then the chance of learning on this step."""
    s, g, learn = params["p_slip"], params["p_guess"], params["p_learn"]
    if correct:
        post = p_known * (1 - s) / (p_known * (1 - s) + (1 - p_known) * g)
    else:
        post = p_known * s / (p_known * s + (1 - p_known) * (1 - g))
    return post + (1 - post) * learn


def laplace_accuracy(right: float, total: float) -> float:
    return (right + 1) / (total + 2)


# ---- ranking ----------------------------------------------------------------------------------------
def spearman_rows(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Spearman between pred[i] and true[i] across the columns, average ranks; NaN where a row is constant."""
    rp = pd.DataFrame(pred).rank(axis=1).to_numpy()
    rt = pd.DataFrame(true).rank(axis=1).to_numpy()
    rp, rt = rp - rp.mean(1, keepdims=True), rt - rt.mean(1, keepdims=True)
    den = np.sqrt((rp**2).sum(1) * (rt**2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (rp * rt).sum(1) / den, np.nan)


def pooled_spearman(pred: np.ndarray, true: np.ndarray) -> float:
    a, b = pd.Series(pred.ravel()).rank().to_numpy(), pd.Series(true.ravel()).rank().to_numpy()
    return float(np.corrcoef(a, b)[0, 1])


def ranking_summary(students: np.ndarray, pred: np.ndarray, true: np.ndarray) -> dict:
    rho = spearman_rows(pred, true)
    per_student = pd.Series(rho).groupby(students).mean()  # NaN rows are skipped
    return {"n_rows": len(rho), "n_undefined": int(np.isnan(rho).sum()), "n_students": int(per_student.notna().sum()),
            "student_mean": float(per_student.mean()), "student_median": float(per_student.median()),
            "row_mean": float(np.nanmean(rho)), "pooled": pooled_spearman(pred, true)}


# ---- collecting events --------------------------------------------------------------------------------
def collect(engine: GlassKTEngine, df: pd.DataFrame, students: set[int]) -> tuple[list[dict], list[dict], dict]:
    """Replay each student. Returns (wrong-answer events, every verified step, counts)."""
    events, steps = [], []
    counts = {"wrong_answers": 0, "events": 0}
    for sid, rows in df[df.student_id.isin(students)].groupby("student_id", sort=True):
        history, prev_true, seen = [], None, set()
        n = np.zeros(N_CONCEPTS)
        right = np.zeros(N_CONCEPTS)
        bkt = np.full(N_CONCEPTS, BKT["p_init"])
        last_idx = np.full(N_CONCEPTS, -1)  # index of the last verified step that required each concept
        n_verified, n_right = 0, 0
        for r in rows.itertuples(index=False):
            true_after = np.array(parse_list(r.true_mastery))
            if r.correct == -1:
                prev_true = true_after  # unverifiable rows leave the latent state alone
                continue
            required = parse_list(r.required_concept_ids)
            step = {"concept_id": int(r.concept_id), "required_concept_ids": required, "correct": int(r.correct),
                    "difficulty": float(r.difficulty_logged)}
            out = engine.update_and_diagnose(history, step)
            history = out["history"]
            in_window = {h["concept_id"] for h in history} | {c for h in history for c in h["required_concept_ids"]}
            gap_before = np.where(last_idx >= 0, n_verified - last_idx, np.inf)  # 1 = the previous verified step; inf = never
            for c in required:
                n[c] += 1
                right[c] += r.correct == 1
                bkt[c] = bkt_update(bkt[c], r.correct == 1)
            n_right += r.correct == 1
            fair_acc = (n_right + 1) / (n_verified + 1 + 2)  # Laplace-smoothed accuracy over every verified step so far, this one included
            steps.append({"student": sid, "pred": np.array(out["mastery_vector"]), "true": true_after,
                          "evidence": out["concept_evidence"]})
            if r.correct == 0:
                counts["wrong_answers"] += 1
                if prev_true is not None:
                    candidates = engine.candidates(step)
                    counts["events"] += 1
                    events.append({
                        "student": sid, "group": r.group, "asked": step["concept_id"], "truth": int(r.true_bottleneck),
                        "candidates": candidates, "n_candidates": len(candidates),
                        "chapter": CHAPTER_OF[step["concept_id"]],
                        "in_window": int(r.true_bottleneck) in in_window,
                        "seen_before": int(r.true_bottleneck) in seen,
                        "mastery": list(out["mastery_vector"]),
                        "laplace": [laplace_accuracy(right[c], n[c]) for c in range(N_CONCEPTS)],
                        "bkt": bkt.tolist(),
                        "evidence": out["concept_evidence"], "attempts_full": n.tolist(),
                        "required": list(required), "gap_before": gap_before, "fair_acc": fair_acc,
                        "true_before": prev_true, "true_after": true_after,
                    })
            seen |= {step["concept_id"], *required}
            last_idx[list(set(required))] = n_verified
            n_verified += 1
            prev_true = true_after
    return events, steps, counts


# ---- tables -----------------------------------------------------------------------------------------
def with_mastery(events: list[dict], key: str) -> list[dict]:
    return [{**e, "mastery": e[key]} for e in events]


def recovery_row(events: list[dict], rule: str = "margin", key: str = "mastery", delta: float = 0.0) -> dict:
    evs = with_mastery(events, key)
    return recovery_metrics(evs, [predict(rule, e, delta, None) for e in evs])


def stratum_row(label: str, events: list[dict], key: str = "mastery") -> dict:
    """Exact-prerequisite accuracy of the margin rule (delta 0) in a stratum, with the random-candidate expectation."""
    prereq = [e for e in events if e["truth"] != e["asked"]]
    row = {"stratum": label, "n_events": len(events), "n_true_prereq": len(prereq)}
    if not prereq:
        return {**row, "margin_exact": None, "random_exact": None, "margin_recall": None, "random_recall": None}
    preds = [predict("margin", {**e, "mastery": e[key]}, 0.0, None) for e in prereq]
    return {**row,
            "margin_exact": float(np.mean([p == e["truth"] for p, e in zip(preds, prereq)])),
            "random_exact": float(np.mean([1 / e["n_candidates"] for e in prereq])),        # picks uniformly, so 1/|candidates|
            "margin_recall": float(np.mean([p != e["asked"] for p, e in zip(preds, prereq)])),
            "random_recall": float(np.mean([(e["n_candidates"] - 1) / e["n_candidates"] for e in prereq]))}


def strata(events: list[dict]) -> dict[str, list[dict]]:
    prereq = [e for e in events if e["truth"] != e["asked"]]
    window = {
        "true bottleneck in the last-50 window": [e for e in prereq if e["in_window"]],
        "not in the window, seen earlier": [e for e in prereq if not e["in_window"] and e["seen_before"]],
        "not in the window, never seen": [e for e in prereq if not e["in_window"] and not e["seen_before"]],
    }
    by_group = {g: [e for e in events if e["group"] == g] for g in GROUPS}
    by_cands = {"1 candidate": [e for e in events if e["n_candidates"] == 1],
                "2 candidates": [e for e in events if e["n_candidates"] == 2],
                "3+ candidates": [e for e in events if e["n_candidates"] >= 3]}
    by_chapter = {CHAPTER_NAMES[i]: [e for e in events if e["chapter"] == i] for i in range(len(CHAPTERS))}
    return {"(a) window (true-prerequisite events only)": window, "(b) group": by_group,
            "(c) number of candidates": by_cands, "(d) chapter of the asked concept": by_chapter}


def noise_rows(events: list[dict], draws: int, sigmas=SIGMAS + EXTRA_SIGMAS) -> list[dict]:
    """True mastery just before the answer plus N(0, sigma), through the same margin rule."""
    rng = np.random.default_rng(SEED)
    rows = []
    for sigma in sigmas:
        results = []
        for _ in range(draws if sigma > 0 else 1):
            noisy = [{**e, "mastery": e["true_before"] + rng.normal(0.0, sigma, N_CONCEPTS)} for e in events]
            results.append(recovery_metrics(noisy, [predict("margin", e, 0.0, None) for e in noisy]))
        rows.append({"sigma": sigma, **{k: float(np.mean([r[k] for r in results])) for k in results[0]}})
    return rows


def equivalent_sigma(rows: list[dict], key: str, value: float) -> float | None:
    """The noise level at which the curve passes `value` (linear interpolation; None if off the grid)."""
    sig = np.array([r["sigma"] for r in rows])
    val = np.array([r[key] for r in rows])
    if not val.min() <= value <= val.max():
        return None
    order = np.argsort(val)
    return float(np.interp(value, val[order], sig[order]))


def rmse(events: list[dict], key: str, truth: str) -> float:
    return float(np.sqrt(np.mean([(np.array(e[key]) - e[truth]) ** 2 for e in events])))


def level_rmse(events: list[dict]) -> float:
    """RMSE of predicting, for every concept, the mean of the true mastery vector (a student-level-only estimate)."""
    return float(np.sqrt(np.mean([np.mean((e["true_before"] - e["true_before"].mean()) ** 2) for e in events])))


def fmt(x, digits: int = 4) -> str:
    if x is None:
        return "n/a"
    return f"{x:.{digits}f}" if isinstance(x, float) else str(x)


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(fmt(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def read_auc(results_dir: Path, head: str = "structured") -> float | None:
    path = results_dir / "glasskt_train.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    row = df[(df["head"] == head) & (df["fold"] == 0)]
    return float(row["auc"].iloc[0]) if len(row) else None


# ---- report -----------------------------------------------------------------------------------------
def build_report(a: dict) -> str:
    ev = a["events"]
    out = [f"# Attribution diagnostics, test fold {a['fold']}", ""]
    out += [f"Q-Matrix `{a['qm_sha'][:12]}`, {a['n_students']} students, {a['counts']['wrong_answers']} wrong answers, of which "
            f"{a['counts']['events']} have a known latent state before the answer and are the events below "
            f"({a['counts']['wrong_answers'] - a['counts']['events']} first-ever answers left out). "
            f"Rule: margin, delta 0.0. Default model: window 50, `artifacts/glasskt_weights.pt`.",
            f"Of the {len(ev)} events, {sum(e['truth'] == e['asked'] for e in ev)} truly blame the asked concept and "
            f"{sum(e['truth'] != e['asked'] for e in ev)} blame a prerequisite or another required concept.", ""]

    # 1
    out += ["## 1. Within-student ranking", "",
            "Spearman between the engine's mastery vector and the true mastery after the step, across the 15 concepts, "
            "computed per step, averaged within each student, then summarised over students. The pooled number ranks all "
            "(step, concept) pairs together, so it also rewards telling students apart.", ""]
    rows = []
    for label, r in (("wrong-answer events", a["rank_events"]), ("every verified step", a["rank_steps"])):
        rows.append([label, r["n_rows"], r["n_students"], r["student_mean"], r["student_median"], r["row_mean"], r["pooled"], r["n_undefined"]])
    out += [table(["rows", "n steps", "n students", "student mean", "student median", "step mean", "pooled", "undefined"], rows), ""]

    # 2
    out += ["## 2. Recovery by stratum (margin rule, delta 0)", "",
            "`margin exact` is the share of true-prerequisite events where the rule names exactly the true prerequisite; "
            "`random exact` is the expectation for a uniformly random candidate (1 / number of candidates). "
            "Recall is the share of true-prerequisite events where the rule blames something other than the asked concept.", ""]
    for title, groups in a["strata"].items():
        rows = [[s["stratum"], s["n_events"], s["n_true_prereq"], s["margin_exact"], s["random_exact"], s["margin_recall"], s["random_recall"]]
                for s in (stratum_row(label, evs) for label, evs in groups.items())]
        out += [f"### {title}", "", table(["stratum", "events", "true-prereq events", "margin exact", "random exact", "margin recall", "random recall"], rows), ""]

    # 3
    model = a["model_row"]
    out += ["## 3. Noise floor", "",
            f"True mastery before the answer plus N(0, sigma) on every concept, through the same rule ({a['draws']} seeded draws per sigma). "
            "Sigma 0 is the best the margin rule can do with perfect mastery. Sigmas above 0.2 are extra, to place the model.", ""]
    rows = [[f"{r['sigma']:.2f}" + (" (extra)" if r["sigma"] in EXTRA_SIGMAS else ""), r["exact_prereq_acc"], r["balanced_acc"], r["prereq_recall"], r["top1"]]
            for r in a["noise"]]
    rows.append(["our model", model["exact_prereq_acc"], model["balanced_acc"], model["prereq_recall"], model["top1"]])
    out += [table(["sigma", "exact prereq", "balanced acc", "prereq recall", "top-1"], rows), ""]
    def on_curve(sigma):
        return f"sigma = {sigma:.3f}" if sigma is not None else f"below the whole curve (worse than sigma {noise_max:.2f})"

    noise_max = max(r["sigma"] for r in a["noise"])
    out += [f"RMSE between our predicted mastery and the true mastery: {fmt(a['rmse_after'])} against the state after the step "
            f"(the same moment), {fmt(a['rmse_before'])} against the state before the answer (the one the noise rows perturb). "
            f"By RMSE alone the model sits at sigma = {a['rmse_before']:.3f}, but the rule needs differences between concepts: "
            f"its exact-prerequisite accuracy is {on_curve(a['sigma_exact'])} and its balanced accuracy is {on_curve(a['sigma_bal'])}.",
            f"For scale, a predictor that knew only each student's average true mastery (the same number for all 15 concepts) "
            f"would have RMSE {fmt(a['rmse_level'])}, which is the within-student spread of true mastery.", ""]

    # 4 and 5
    out += ["## 4. Alternative estimators, same margin rule, full history", "",
            "Laplace: per concept, (right + 1) / (attempts + 2), crediting every required concept of a step. "
            f"BKT: per concept, p_init {BKT['p_init']}, p_learn {BKT['p_learn']}, p_slip {BKT['p_slip']}, p_guess {BKT['p_guess']}, "
            "updated on every required concept. Both read the student's whole history (no 50-step window) and include the current "
            "wrong answer. Their RMSE is only a rough guide: they are on a different scale from latent mastery.", ""]
    rows = [[r["label"], r["top1"], r["balanced_acc"], r["prereq_recall"], r["prereq_precision"], r["exact_prereq_acc"], r["student_spearman"], r["rmse"]]
            for r in a["estimators"]]
    out += [table(["estimator", "top-1", "balanced acc", "prereq recall", "prereq precision", "exact prereq", "within-student Spearman", "RMSE"], rows), ""]

    out += ["## 5. Window variant (trained and read with a 200-step window)", ""]
    w = a["window"]
    if w is None:
        out += ["Not run: no variant weights were found (`make train-w200` first).", ""]
    else:
        rows = [[r["label"], r["auc"], r["student_spearman"], r["pooled"], r["top1"], r["balanced_acc"], r["prereq_recall"], r["prereq_precision"], r["exact_prereq_acc"]] for r in w]
        out += ["Same seed, data and folds; only `max_len` (and the engine `window`) changes. The default is unchanged. "
                "AUC is on all next-step targets of the test fold, the other columns on the wrong-answer events.", "",
                table(["model", "test AUC", "within-student Spearman", "pooled Spearman", "top-1", "balanced acc", "prereq recall", "prereq precision", "exact prereq"], rows), ""]

    out += ["## Conclusion", ""]
    out += [a["conclusion"].strip() or "(no conclusion file)", ""]
    return "\n".join(out)


def evaluate_model(engine: GlassKTEngine, df: pd.DataFrame, students: set[int], estimators: bool = False) -> dict:
    events, steps, counts = collect(engine, df, students)
    sids = np.array([e["student"] for e in events])
    pred = np.array([e["mastery"] for e in events])
    after = np.array([e["true_after"] for e in events])
    out = {"events": events, "counts": counts, "model_row": recovery_row(events),
           "rank_events": ranking_summary(sids, pred, after),
           "rank_steps": ranking_summary(np.array([s["student"] for s in steps]), np.array([s["pred"] for s in steps]),
                                         np.array([s["true"] for s in steps]))}
    out["student_spearman"] = out["rank_events"]["student_mean"]
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--data", default="data/synth_15c.csv")
    ap.add_argument("--folds", default="data/folds.json")
    ap.add_argument("--config", default="artifacts/config.json")
    ap.add_argument("--w200", default="results/tmp/w200", help="directory with the max_len 200 weights and config")
    ap.add_argument("--results", default="results", help="directory of the default model's glasskt_train.csv")
    ap.add_argument("--conclusion", default="results/attribution_diag_conclusion.txt")
    ap.add_argument("--out", default="results/attribution_diag_fold0.md")
    ap.add_argument("--draws", type=int, default=20)
    args = ap.parse_args(argv)

    config_path = Path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    folds = json.loads(Path(args.folds).read_text(encoding="utf-8"))["folds"]
    assert config["train"]["fold"] == args.fold, "config.json is for another fold"
    students = set(folds[args.fold])
    df = pd.read_csv(args.data, usecols=COLUMNS)

    base = evaluate_model(GlassKTEngine(weights_path=config_path.with_name("glasskt_weights.pt")), df, students)
    events = base["events"]

    noise = noise_rows(events, args.draws)
    true_after = np.array([e["true_after"] for e in events])
    sids = np.array([e["student"] for e in events])

    def estimator(label, key):
        pred = np.array([e[key] for e in events])
        return {"label": label, **recovery_row(events, key=key), "student_spearman": ranking_summary(sids, pred, true_after)["student_mean"],
                "rmse": rmse(events, key, "true_after")}

    estimators = [estimator("GlassKT, window 50 (default)", "mastery"),
                  estimator("Laplace accuracy, full history", "laplace"),
                  estimator("BKT, full history", "bkt")]
    for label, rule in (("always asked", "always_asked"), ("lowest mastery (GlassKT)", "lowest_mastery")):
        estimators.append({"label": label, **recovery_row(events, rule=rule), "student_spearman": None, "rmse": None})
    estimators.append({"label": "oracle: true mastery, sigma 0", **noise[0], "student_spearman": 1.0, "rmse": 0.0})

    window = None
    w200_dir = Path(args.w200)
    if (w200_dir / "glasskt_weights.pt").exists():
        variant = evaluate_model(GlassKTEngine(weights_path=w200_dir / "glasskt_weights.pt", window=200), df, students)
        base_auc, var_auc = read_auc(Path(args.results)), read_auc(w200_dir)
        window = [{"label": "window 50 (default)", "auc": base_auc, "student_spearman": base["rank_events"]["student_mean"],
                   "pooled": base["rank_events"]["pooled"], **base["model_row"]},
                  {"label": "window 200 (variant)", "auc": var_auc, "student_spearman": variant["rank_events"]["student_mean"],
                   "pooled": variant["rank_events"]["pooled"], **variant["model_row"]}]

    conclusion_path = Path(args.conclusion)
    report = build_report({
        "fold": args.fold, "qm_sha": qmatrix_sha256(), "n_students": len(students), "counts": base["counts"], "events": events,
        "rank_events": base["rank_events"], "rank_steps": base["rank_steps"], "strata": strata(events),
        "noise": noise, "model_row": base["model_row"], "draws": args.draws,
        "rmse_after": rmse(events, "mastery", "true_after"), "rmse_before": rmse(events, "mastery", "true_before"),
        "rmse_level": level_rmse(events),
        "sigma_exact": equivalent_sigma(noise, "exact_prereq_acc", base["model_row"]["exact_prereq_acc"]),
        "sigma_bal": equivalent_sigma(noise, "balanced_acc", base["model_row"]["balanced_acc"]),
        "estimators": estimators, "window": window,
        "conclusion": conclusion_path.read_text(encoding="utf-8") if conclusion_path.exists() else "",
    })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

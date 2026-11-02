"""How much data per concept does attribution need? A sweep over sequence length.

    python eval/sample_complexity.py [--lengths 50 100 200 400] [--n 1000]

For each length L: regenerate the synthetic students (fixed n, seed 42, every student with exactly L rows),
train GlassKT on fold 0 with max_len = min(L, 200), replay test fold 0, and score GlassKT (window
min(L, 200)) and BKT (full history) on the wrong-answer events with the margin rule at delta 0 and no
evidence gate (the diagnostic question is what the estimate itself supports). Data and weights go to
results/tmp/sweep/ (not committed); resumable, `--force` redoes everything. Outputs: results/sample_complexity_fold0.csv
and .md, and figures/sample_complexity.png.

Evaluation only: it reads `true_mastery` and `true_bottleneck`, which training never sees.
Responses per concept = the mean, over wrong-answer events, of the mean over the 15 concepts of verified
attempts so far (each required concept of a step is one attempt; the whole history, not the window).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import attribution_diag as diag  # noqa: E402  (sibling script: events, ranking, noise floor)

from glasskt import GlassKTEngine  # noqa: E402
from glasskt.constants import N_CONCEPTS, SEED  # noqa: E402
from glasskt.qmatrix import load_qmatrix  # noqa: E402
from glasskt.synth import SynthConfig, generate, write_csv, write_folds  # noqa: E402
from glasskt.train import run_fold  # noqa: E402

LENGTHS = (50, 100, 200, 400)
NOISE_SIGMAS = (0.0, 0.05, 0.1, 0.15, 0.2)
MAX_WINDOW = 200
ESTIMATORS = (("GlassKT", "mastery"), ("BKT", "bkt"))
TARGET = 0.6
MAX_EXTRAPOLATION = 1000.0  # responses per concept; beyond this the straight line is not a meaningful estimate
# palette slots from the dataviz skill (blue, orange); neutral inks for references
BLUE, ORANGE, INK, MUTED, GRID, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e3e2de", "#fcfcfb"


def prepare(length: int, n: int, root: Path, epochs: int, force: bool) -> Path:
    """Data and trained fold-0 weights for one length; returns the directory."""
    d = root / f"L{length}"
    csv, folds, weights = d / "synth_15c.csv", d / "folds.json", d / "glasskt_weights.pt"
    if force or not csv.exists():
        t0 = time.time()
        result = generate(n, SEED, load_qmatrix(), SynthConfig(len_min=length, len_max=length))
        write_csv(result.rows, csv)
        write_folds(result.groups, SEED, folds)
        print(f"L={length}: generated {len(result.rows)} rows in {time.time() - t0:.0f}s", flush=True)
    if force or not weights.exists():
        t0 = time.time()
        run_fold(csv, folds, 0, out=weights, results_dir=d, max_epochs=epochs, max_len=min(length, MAX_WINDOW), log=lambda *a: None)
        print(f"L={length}: trained (max_len {min(length, MAX_WINDOW)}) in {time.time() - t0:.0f}s", flush=True)
    return d


def read_auc(d: Path) -> float | None:
    return diag.read_auc(d)


def score_length(length: int, d: Path, fold: int = 0) -> tuple[list[dict], dict]:
    """Rows (one per estimator) and the noise-floor rows for one sequence length."""
    folds = json.loads((d / "folds.json").read_text())["folds"]
    df = pd.read_csv(d / "synth_15c.csv", usecols=diag.COLUMNS)
    window = min(length, MAX_WINDOW)
    engine = GlassKTEngine(weights_path=d / "glasskt_weights.pt", window=window)
    events, _, counts = diag.collect(engine, df, set(folds[fold]))
    sids = np.array([e["student"] for e in events])
    true_after = np.array([e["true_after"] for e in events])
    resp = float(np.mean([np.mean(e["attempts_full"]) for e in events]))
    resp_window = float(np.mean([np.mean(e["evidence"]) for e in events]))
    level = diag.level_rmse(events)
    random_exact = diag.stratum_row("all", events)["random_exact"]
    noise = diag.noise_rows(events, draws=5, sigmas=NOISE_SIGMAS)
    rows = []
    for label, key in ESTIMATORS:
        pred = np.array([e[key] for e in events])
        rec = diag.recovery_row(events, key=key)
        rows.append({"length": length, "estimator": label, "window": window if label == "GlassKT" else "full",
                     "n_events": len(events), "resp_per_concept": resp, "resp_per_concept_window": resp_window if label == "GlassKT" else resp,
                     "student_spearman": diag.ranking_summary(sids, pred, true_after)["student_mean"],
                     "rmse": diag.rmse(events, key, "true_after"), "level_rmse": level,
                     "exact_prereq": rec["exact_prereq_acc"], "random_exact": random_exact, "balanced_acc": rec["balanced_acc"],
                     "prereq_recall": rec["prereq_recall"], "auc": read_auc(d) if label == "GlassKT" else None})
    return rows, {"length": length, "noise": noise, "events": len(events), "wrong_answers": counts["wrong_answers"]}


def crossing(points: list[tuple[float, float]], level: float) -> tuple[str, float | None]:
    """Where a curve of (responses per concept, accuracy) first reaches `level`: ('reached', x) by linear
    interpolation in log2(x), ('at the first point', x0), or ('not reached', None)."""
    pts = sorted(points)
    if pts[0][1] >= level:
        return "at the first point", pts[0][0]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 < level <= y1:
            t = (level - y0) / (y1 - y0)
            return "reached", float(2 ** (np.log2(x0) + t * (np.log2(x1) - np.log2(x0))))
    return "not reached", None


def extrapolate(points: list[tuple[float, float]], level: float) -> float | None:
    """Responses per concept at which a straight line through the last two points (accuracy vs log2 x) hits `level`."""
    pts = sorted(points)[-2:]
    (x0, y0), (x1, y1) = pts
    slope = (y1 - y0) / (np.log2(x1) - np.log2(x0))
    if slope <= 0:
        return None
    needed = float(2 ** (np.log2(x1) + (level - y1) / slope))
    return needed if needed <= MAX_EXTRAPOLATION else None   # a nearly flat curve gives an absurd number


def plot(rows: list[dict], noise: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED)

    series = {label: sorted((r["resp_per_concept"], r["exact_prereq"], r["length"]) for r in rows if r["estimator"] == label) for label, _ in ESTIMATORS}
    xs = [x for x, _, _ in series["GlassKT"]]
    xmin, xmax = min(xs) * 0.8, max(xs) * 1.25
    # reference lines: the noise floor (true mastery + N(0, sigma)), the random-candidate expectation, the 0.6 target
    for sigma in NOISE_SIGMAS[1:]:
        y = float(np.mean([next(r for r in n["noise"] if r["sigma"] == sigma)["exact_prereq_acc"] for n in noise.values()]))
        ax.axhline(y, color=MUTED, linestyle=":", linewidth=1.2, zorder=1)
        ax.text(xmax, y, f" noise sigma {sigma:g}", va="center", ha="left", fontsize=8, color=MUTED)
    rand = float(np.mean([r["random_exact"] for r in rows]))
    ax.axhline(rand, color=INK, linestyle="--", linewidth=1.2, zorder=1)
    ax.text(xmax, rand, " random candidate", va="center", ha="left", fontsize=8, color=INK)
    ax.axhline(TARGET, color=INK, linestyle="-", linewidth=0.8, alpha=0.5, zorder=1)
    ax.text(xmin, TARGET - 0.012, " 0.6 target", va="top", ha="left", fontsize=8, color=INK)

    for (label, _), color, marker in zip(ESTIMATORS, (BLUE, ORANGE), ("o", "s")):
        pts = series[label]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linewidth=2, marker=marker, markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=label, zorder=3)
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x:.1f}\nL={length}" for x, _, length in series["GlassKT"]])
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("responses per concept (mean verified attempts so far, per concept)", color=INK)
    ax.set_ylabel("exact-prerequisite accuracy (margin rule, delta 0)", color=INK)
    ax.set_title("Exact-prerequisite accuracy against data per concept, test fold 0", color=INK, loc="left", fontsize=11)
    ax.legend(frameon=False, loc="upper left", labelcolor=INK)
    fig.subplots_adjust(right=0.78)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def build_report(rows: list[dict], noise: dict, info: dict, conclusion: str) -> str:
    diag_fmt = diag.fmt
    out = ["# Sample complexity of attribution, test fold 0", "",
           f"{info['n']} synthetic students per length, seed {SEED}, every student with exactly L rows; GlassKT trained on fold 0 with "
           f"max_len = min(L, {MAX_WINDOW}) and read with the same window, BKT (p_init 0.3, p_learn 0.1, p_slip 0.1, p_guess 0.2) on the full "
           "history. Events are wrong answers with a known latent state before the answer; the rule is margin, delta 0, no evidence gate. "
           "`RMSE` is predicted vs true mastery after the step; `level RMSE` is the RMSE of predicting each event's own average true "
           "mastery for every concept (an oracle student-level predictor). Random exact is the expectation for a random candidate.", ""]
    out += ["## Per length and estimator", ""]
    table_rows = [[r["length"], r["estimator"], r["n_events"], r["resp_per_concept"], r["student_spearman"], r["rmse"], r["level_rmse"],
                   r["exact_prereq"], r["random_exact"], r["balanced_acc"], r["auc"]] for r in rows]
    out += [diag.table(["L", "estimator", "events", "responses per concept", "within-student Spearman", "RMSE", "level RMSE",
                        "exact prereq", "random exact", "balanced acc", "test AUC"], table_rows), ""]
    out += ["GlassKT sees the last `window` steps only, so its evidence per concept is lower than the full-history figure when L > 200: "
            + ", ".join(f"L={r['length']}: {r['resp_per_concept_window']:.1f}" for r in rows if r["estimator"] == "GlassKT") + " responses per concept.", ""]
    out += ["## Noise floor (true mastery + N(0, sigma), exact-prerequisite accuracy)", ""]
    header = ["L"] + [f"sigma {s:g}" for s in NOISE_SIGMAS]
    out += [diag.table(header, [[n["length"]] + [next(r for r in n["noise"] if r["sigma"] == s)["exact_prereq_acc"] for s in NOISE_SIGMAS]
                                for n in noise.values()]), ""]
    out += ["## Crossings", ""]
    for label, _ in ESTIMATORS:
        pts = [(r["resp_per_concept"], r["exact_prereq"]) for r in rows if r["estimator"] == label]
        above_random = [(r["length"], r["resp_per_concept"]) for r in rows if r["estimator"] == label and r["exact_prereq"] > r["random_exact"]]
        status, x = crossing(pts, TARGET)
        beat = (f"first beats random at L={above_random[0][0]} ({above_random[0][1]:.1f} responses per concept)" if above_random
                else f"never beats random up to {max(p[0] for p in pts):.1f} responses per concept")
        reach = f"reaches {TARGET} at about {x:.1f} responses per concept" if x else f"does not reach {TARGET} (max {max(p[1] for p in pts):.3f})"
        guess = ""
        if status == "not reached":
            ex = extrapolate(pts, TARGET)
            guess = f"; straight-line extrapolation (accuracy vs log2 responses, last two points) would need about {ex:.0f}" if ex else "; the curve is flat or falling at the end, so a straight-line extrapolation is not meaningful"
        out.append(f"- {label}: {beat}; {reach}{guess}.")
    out += ["", "![exact-prerequisite accuracy against responses per concept](../figures/sample_complexity.png)", "",
            "## Conclusion", "", conclusion.strip() or "(no conclusion file)", ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lengths", type=int, nargs="+", default=list(LENGTHS))
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=50, help="maximum training epochs")
    ap.add_argument("--work-dir", default="results/tmp/sweep")
    ap.add_argument("--csv", default="results/sample_complexity_fold0.csv")
    ap.add_argument("--md", default="results/sample_complexity_fold0.md")
    ap.add_argument("--figure", default="figures/sample_complexity.png")
    ap.add_argument("--conclusion", default="results/sample_complexity_conclusion.txt")
    ap.add_argument("--force", action="store_true", help="regenerate data and retrain even if they exist")
    args = ap.parse_args(argv)

    rows, noise = [], {}
    for length in args.lengths:
        d = prepare(length, args.n, Path(args.work_dir), args.epochs, args.force)
        r, n = score_length(length, d)
        rows += r
        noise[length] = n
        print(f"L={length}: {n['events']} events, " + ", ".join(f"{x['estimator']} exact {x['exact_prereq']:.3f}" for x in r), flush=True)

    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(5).to_csv(csv_path, index=False)
    plot(rows, noise, Path(args.figure))
    conclusion_path = Path(args.conclusion)
    report = build_report(rows, noise, {"n": args.n}, conclusion_path.read_text(encoding="utf-8") if conclusion_path.exists() else "")
    Path(args.md).write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

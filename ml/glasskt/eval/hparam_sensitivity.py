"""Hyperparameter sensitivity of GlassKT on the synthetic set (handbook, Member 1).

    python eval/hparam_sensitivity.py run    [--folds 0 1 2 3 4] [--max-epochs 50]
    python eval/hparam_sensitivity.py report

One setting at a time is moved away from the default (lr 1e-3, hidden 64, dropout 0.2, decay init 0.1); the full grid
is skipped on purpose. Variants: lr {1e-4, 1e-5}, hidden {128, 256}, dropout {0.5}, decay init {0.01, 1.0}, so the
study is the default plus 7 variants, each over the 5 outer folds (test fold k, validation fold (k + 1) % 5) = 40 runs.
Batch size 64, patience 5, max_epochs 50 and seed 42 are never changed. max_epochs is NOT raised for the slow learning
rates: a run that stops at the cap is recorded (hit_epoch_cap) and reported as a cap effect, not as a property of the lr.

Decay init: the handbook gives no values. The learned attention decay is softplus(theta) per head with the default 0.1,
which is a mild recency bias (a key 10 steps back is down-weighted by e^-1 in the logit). 0.01 is almost no decay (a
plain transformer at the start, the model has to learn recency) and 1.0 is strong decay (attention starts nearly
restricted to the last few steps). One decade either side of the default covers both limits.

`run` appends one row per (setting, value, fold) to results/hparam_sensitivity.csv as soon as it finishes and skips
rows that exist. The default is run first and must reproduce the synthetic GlassKT rows of results/baselines.csv to
1e-6 per fold, or the run stops. `report` writes results/hparam_sensitivity_summary.csv, results/hparam_sensitivity.md
and figures/hparam_sensitivity.png.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from glasskt.baselines import TRAIN_DEFAULTS, check_windows, count_params, synth_windows, train_and_score
from glasskt.constants import N_CONCEPTS, SEED
from glasskt.model import GlassKT
from glasskt.train import seed_everything

PKG = Path(__file__).resolve().parents[1]
DEFAULT = {"lr": 1e-3, "hidden": 64, "dropout": 0.2, "theta_init": 0.1}
SETTINGS = ("lr", "hidden", "dropout", "theta_init")
VARIANTS = {"lr": (1e-4, 1e-5), "hidden": (128, 256), "dropout": (0.5,), "theta_init": (0.01, 1.0)}
PANEL_TITLE = {"lr": "Learning rate", "hidden": "Hidden size", "dropout": "Dropout", "theta_init": "Decay initialisation"}
FOLDS = (0, 1, 2, 3, 4)
FIELDS = ["setting", "value", "fold", "auc", "acc", "f1", "rmse", "params", "best_epoch", "epochs_run", "hit_epoch_cap", "train_seconds"]
REPRO_TOL = 1e-6


def fmt(v: float) -> str:
    """The text stored in the `value` column: a round-trippable number (hidden as an int)."""
    return str(int(v)) if float(v).is_integer() else repr(float(v))


def study_grid() -> list[tuple[str, str, dict]]:
    """(setting, value, config) for the default and every one-at-a-time variant, default first. 1 + 7 entries."""
    grid = [("default", "default", dict(DEFAULT))]
    for s in SETTINGS:
        for v in VARIANTS[s]:
            grid.append((s, fmt(v), {**DEFAULT, s: int(v) if s == "hidden" else float(v)}))
    return grid


def finished(path: Path) -> set[tuple[str, str, int]]:
    if not Path(path).exists():
        return set()
    with Path(path).open(newline="", encoding="utf-8") as f:
        return {(r["setting"], r["value"], int(r["fold"])) for r in csv.DictReader(f)}


def append_row(path: Path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def run_one(windows: dict, cfg: dict, max_epochs: int = TRAIN_DEFAULTS["max_epochs"], log=lambda *a: None) -> dict:
    """Same path as baselines.run_window_model("glasskt"): seed, build, train_and_score. Only the four settings differ."""
    seed_everything(SEED)
    model = GlassKT(N_CONCEPTS, hidden=int(cfg["hidden"]), dropout=float(cfg["dropout"]), theta_init=float(cfg["theta_init"]))
    for split, w in windows.items():
        check_windows(w, N_CONCEPTS, f"glasskt {split} windows")
    hyper = {"lr": float(cfg["lr"]), "max_epochs": max_epochs}
    out = train_and_score(model, windows["train"], windows["val"], windows["test"], hyper)
    out["params"] = count_params(model)
    return out


def make_row(setting: str, value: str, fold: int, m: dict, max_epochs: int) -> dict:
    return {"setting": setting, "value": value, "fold": fold, **{k: round(float(m[k]), 6) for k in ("auc", "acc", "f1", "rmse")},
            "params": int(m["params"]), "best_epoch": int(m["best_epoch"]), "epochs_run": int(m["epochs_run"]),
            "hit_epoch_cap": int(m["epochs_run"] == max_epochs), "train_seconds": round(float(m["train_seconds"]), 1)}


def check_reproduction(results: Path, baselines: Path, folds=FOLDS) -> dict[int, float]:
    """Per-fold |our default AUC - baselines.csv synthetic glasskt AUC|. Raises if any exceeds REPRO_TOL."""
    ours = pd.read_csv(results)
    ours = ours[ours["setting"] == "default"].set_index("fold")["auc"]
    base = pd.read_csv(baselines)
    base = base[(base["dataset"] == "synthetic") & (base["model"] == "glasskt")].set_index("fold")["auc"]
    diffs = {int(k): abs(float(ours[k]) - float(base[k])) for k in folds if k in ours.index and k in base.index}
    missing = [k for k in folds if k not in diffs]
    bad = {k: d for k, d in diffs.items() if d > REPRO_TOL}
    if missing or bad:
        raise SystemExit(f"default does NOT reproduce baselines.csv: missing folds {missing}, differences over {REPRO_TOL}: {bad}")
    return diffs


def run_study(results: Path, baselines: Path, windows_for, folds=FOLDS, max_epochs: int = TRAIN_DEFAULTS["max_epochs"],
              runner=run_one, log=print, check=True) -> int:
    """Run every unfinished (setting, value, fold). `windows_for(fold)` returns the windows; returns the number of runs done."""
    done = finished(results)
    n = 0
    for setting, value, cfg in study_grid():
        for fold in folds:
            if (setting, value, fold) in done:
                continue
            m = runner(windows_for(fold), cfg, max_epochs)
            append_row(results, make_row(setting, value, fold, m, max_epochs))
            n += 1
            log(f"{setting}={value} fold {fold}: auc {m['auc']:.4f} best_epoch {m['best_epoch']} epochs_run {m['epochs_run']} "
                f"{m['train_seconds']}s")
        if setting == "default" and check:
            diffs = check_reproduction(results, baselines, folds)
            log(f"reproduction check passed: max per-fold |diff| vs baselines.csv = {max(diffs.values()):.2e}")
    return n


# ---- report ----------------------------------------------------------------------------------------------------------
def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per variant (default first): mean +- sample std of each metric over folds, delta AUC vs the default as the mean of
    the per-fold differences (paired by fold) with the sample std of those differences, epochs and cap hits."""
    d = df[df["setting"] == "default"].set_index("fold")
    rows = []
    for setting, value, _ in study_grid():
        g = df[(df["setting"] == setting) & (df["value"].astype(str) == value)].set_index("fold")
        if g.empty:
            continue
        paired = (g["auc"] - d["auc"].reindex(g.index)).dropna()
        sd = lambda s: float(s.std(ddof=1)) if len(s) > 1 else float("nan")
        rows.append({"setting": setting, "value": value, "n_folds": len(g),
                     "auc_mean": g["auc"].mean(), "auc_std": sd(g["auc"]),
                     "delta_auc": float(paired.mean()), "delta_auc_paired_std": sd(paired),
                     "acc_mean": g["acc"].mean(), "f1_mean": g["f1"].mean(), "rmse_mean": g["rmse"].mean(),
                     "params": int(g["params"].iloc[0]), "best_epoch_mean": g["best_epoch"].mean(),
                     "epochs_run_mean": g["epochs_run"].mean(), "epochs_run_max": int(g["epochs_run"].max()),
                     "cap_hits": int(g["hit_epoch_cap"].sum()), "train_seconds_mean": g["train_seconds"].mean()})
    return pd.DataFrame(rows)


def verdict(delta: float, sd: float, n: int) -> str:
    """'better' / 'worse' / 'no clear change': the paired mean must exceed 2 standard errors and 0.005 AUC."""
    se = sd / math.sqrt(n) if n > 1 and not math.isnan(sd) else float("inf")
    if abs(delta) > 2 * se and abs(delta) > 0.005:
        return "better" if delta > 0 else "worse"
    return "no clear change"


def reading(s: pd.DataFrame, max_epochs: int) -> str:
    lines = []
    for setting in SETTINGS:
        g = s[s["setting"] == setting]
        parts = []
        for _, r in g.iterrows():
            v = verdict(r["delta_auc"], r["delta_auc_paired_std"], int(r["n_folds"]))
            cap = f", cap hit in {int(r['cap_hits'])} of {int(r['n_folds'])} folds" if r["cap_hits"] else ""
            parts.append(f"{r['value']}: {r['delta_auc']:+.4f} AUC ({v}{cap})")
        lines.append(f"- {PANEL_TITLE[setting]}: " + "; ".join(parts) + ".")
    swing = {st: float(s[s["setting"] == st]["delta_auc"].abs().max()) for st in SETTINGS}
    order = sorted(swing, key=swing.get, reverse=True)
    capped = s[s["cap_hits"] > 0]
    text = ["## Reading", "",
            "Each line is the mean over folds of (variant AUC minus default AUC on the same test fold), so fold difficulty cancels.",
            "A change counts as clear only when the paired mean is more than 2 standard errors from zero and larger than 0.005 AUC;",
            "with 5 folds and one seed this is a screen, not a significance test.", ""] + lines + [""]
    text.append(f"Largest swing by setting (max |delta AUC|): " + ", ".join(f"{PANEL_TITLE[k]} {swing[k]:.4f}" for k in order) + ".")
    if len(capped):
        names = ", ".join(f"{r['setting']}={r['value']}" for _, r in capped.iterrows())
        text += ["", f"Cap caveat: {names} reached the {max_epochs}-epoch cap in at least one fold, so early stopping did not "
                     "trigger and the model was still improving or had not settled. max_epochs was deliberately not raised. "
                     "That result says what this lr gives within the fixed budget, and is not evidence that this lr is bad "
                     "at convergence. The default lr 1e-3 stops long before the cap (see epochs_run)."]
    return "\n".join(text)


def md_table(s: pd.DataFrame) -> str:
    out = ["| setting | value | AUC (mean +- std) | delta AUC vs default (paired std) | best epoch | epochs run (max) | cap hits |",
           "|---|---|---|---|---|---|---|"]
    for _, r in s.iterrows():
        dl = "-" if r["setting"] == "default" else f"{r['delta_auc']:+.4f} ({r['delta_auc_paired_std']:.4f})"
        out.append(f"| {r['setting']} | {r['value']} | {r['auc_mean']:.4f} +- {r['auc_std']:.4f} | {dl} | {r['best_epoch_mean']:.1f} | "
                   f"{r['epochs_run_mean']:.1f} ({int(r['epochs_run_max'])}) | {int(r['cap_hits'])}/{int(r['n_folds'])} |")
    return "\n".join(out)


def plot(s: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, muted, grid, blue = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9", "#2a78d6"
    d = s[s["setting"] == "default"].iloc[0]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8), sharey=True, facecolor=surface)
    lo = float((s["auc_mean"] - s["auc_std"]).min())
    hi = float((s["auc_mean"] + s["auc_std"]).max())
    pad = 0.15 * (hi - lo)
    for ax, setting in zip(axes, SETTINGS):
        pts = [(float(DEFAULT[setting]), d, True)]
        for _, r in s[s["setting"] == setting].iterrows():
            pts.append((float(r["value"]), r, False))
        pts.sort(key=lambda t: t[0])
        xs = np.arange(len(pts))
        ax.set_facecolor(surface)
        ax.errorbar(xs, [p[1]["auc_mean"] for p in pts], yerr=[p[1]["auc_std"] for p in pts], color=blue, marker="o", ms=6,
                    lw=1.6, capsize=4, zorder=3)
        for x, (v, r, is_def) in zip(xs, pts):
            if is_def:
                ax.plot([x], [r["auc_mean"]], marker="o", ms=11, mfc="none", mec=ink, mew=1.4, zorder=4)
                ax.annotate("default", (x, r["auc_mean"]), textcoords="offset points", xytext=(0, 13), ha="center", fontsize=8, color=ink)
            elif r["cap_hits"]:
                ax.annotate(f"hit epoch cap in {int(r['cap_hits'])}/{int(r['n_folds'])}",
                            (x, r["auc_mean"]), textcoords="offset points", xytext=(0, -20), ha="center", fontsize=8, color=muted)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{v:g}" for v, _, _ in pts], color=muted)
        ax.set_xlim(-0.5, len(pts) - 0.5)
        ax.set_title(PANEL_TITLE[setting], fontsize=11, color=ink, loc="left")
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(grid)
        ax.tick_params(colors=muted, length=0)
    axes[0].set_ylabel("Test AUC (mean over 5 folds, bars = std)", color=muted)
    axes[0].set_ylim(lo - pad, hi + pad)
    fig.suptitle("GlassKT hyperparameter sensitivity on synthetic data (one setting changed at a time)", x=0.01, ha="left",
                 fontsize=12, color=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def report(results: Path, summary: Path, md: Path, fig: Path, max_epochs: int = TRAIN_DEFAULTS["max_epochs"]) -> pd.DataFrame:
    df = pd.read_csv(results)
    s = build_summary(df)
    s.round(6).to_csv(summary, index=False)
    n_folds = int(s["n_folds"].min())
    body = [f"# GlassKT hyperparameter sensitivity (synthetic, {n_folds} folds)", "",
            "One setting changed at a time from the default (lr 1e-3, hidden 64, dropout 0.2, decay init 0.1); the full grid is skipped.",
            "Batch 64, patience 5, max_epochs 50 and seed 42 are fixed. Test fold k, validation fold (k + 1) % 5. The default row",
            "reproduces the synthetic GlassKT rows of results/baselines.csv. Decay init is the starting value of softplus(theta) in the",
            "attention decay; the handbook gives no values, so 0.01 (almost no recency bias) and 1.0 (strong) bracket the default 0.1.", "",
            md_table(s), "", reading(s, max_epochs), "",
            "Figure: figures/hparam_sensitivity.png. Per-run rows: results/hparam_sensitivity.csv.", ""]
    Path(md).write_text("\n".join(body), encoding="utf-8")
    plot(s, fig)
    return s


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--data", default=str(PKG / "data" / "synth_15c.csv"))
    ap.add_argument("--folds-file", default=str(PKG / "data" / "folds.json"))
    ap.add_argument("--folds", type=int, nargs="+", default=list(FOLDS))
    ap.add_argument("--max-epochs", type=int, default=TRAIN_DEFAULTS["max_epochs"])
    ap.add_argument("--results", default=str(PKG / "results" / "hparam_sensitivity.csv"))
    ap.add_argument("--baselines", default=str(PKG / "results" / "baselines.csv"))
    a = ap.parse_args(argv)
    results = Path(a.results)
    if a.cmd == "run":
        cache: dict = {}

        def windows_for(fold):
            if fold not in cache:
                cache.clear()
                cache[fold] = synth_windows(a.data, a.folds_file, fold)
            return cache[fold]

        n = run_study(results, Path(a.baselines), windows_for, tuple(a.folds), a.max_epochs, check=tuple(a.folds) == FOLDS)
        print(f"{n} runs done, {len(finished(results))} rows in {results}")
    else:
        s = report(results, PKG / "results" / "hparam_sensitivity_summary.csv", PKG / "results" / "hparam_sensitivity.md",
                   PKG / "figures" / "hparam_sensitivity.png", a.max_epochs)
        print(s[["setting", "value", "auc_mean", "auc_std", "delta_auc", "delta_auc_paired_std", "epochs_run_mean", "cap_hits"]].to_string())


if __name__ == "__main__":
    main()

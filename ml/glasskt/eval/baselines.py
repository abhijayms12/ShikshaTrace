"""The handbook metrics table: BKT, DKT, DKVMN, SAKT, AKT and GlassKT on synthetic and ASSISTments data.

    python eval/baselines.py synth  [--data data/synth_15c.csv] [--folds data/folds.json] [--models ...] [--fold 0 1 2 3 4]
    python eval/baselines.py report [--results results/baselines.csv]
    python scripts/run_assist_baselines.py --dataset assist2009     # the ASSISTments rows (see that script)

`synth` appends one row per (dataset, model, fold) to results/baselines.csv as soon as it finishes and skips
rows that exist, so an interrupted run resumes; the ASSISTments rows come from scripts/run_assist_baselines.py.
Nothing is tuned: every model runs with its defaults (recorded in the hyperparams_json column). `report` writes
results/baselines_summary.csv (mean and sample standard deviation over folds), results/baselines_table.md and
figures/baselines_auc.png.

Evaluation is at the concept level. Synthetic: every verified step after a student's first. ASSISTments: every row of
pyKT's expanded sequences except those of a chunk's first question. All models in a dataset score the same targets
(checked: label by label on ASSISTments, by counts on synthetic); `scoring` in hyperparams_json records them.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from glasskt.baselines import DISPLAY, MODELS, append_result, done_keys, run_window_model, synth_windows

METRICS = ("auc", "acc", "f1", "rmse")
LOWER_IS_BETTER = {"rmse"}
DATASET_LABEL = {"synthetic": "Synthetic", "assist2009": "ASSIST2009", "assist2015": "ASSIST2015", "assist2017": "ASSIST2017"}
DEFAULT_OUT = "results/baselines.csv"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def record(out, dataset: str, model: str, fold: int, result: dict) -> None:
    append_result(out, dataset, model, fold, result, {**result["hyperparams"], "scoring": result["scoring"]})
    log(f"{dataset} {model} fold {fold}: auc {result['auc']:.4f} acc {result['acc']:.4f} f1 {result['f1']:.4f} rmse {result['rmse']:.4f} "
        f"({result['params']} params, {result['train_seconds']}s)")


def cmd_synth(a) -> None:
    from glasskt import pykt_adapter as pa

    work = Path(a.work_dir)
    done = done_keys(a.out)
    for fold in a.fold:
        todo = [m for m in a.models if ("synthetic", m, fold) not in done]
        if not todo:
            continue
        windows = synth_windows(a.data, a.folds, fold) if {"dkt", "sakt", "glasskt"} & set(todo) else None
        config = None
        targets = set()
        for model in todo:
            if model in ("bkt", "dkvmn", "akt") and config is None:
                config = pa.write_synth_for_pykt(a.data, a.folds, fold, work / f"synth_fold{fold}")
            if model == "bkt":
                result = pa.run_bkt(config, "synth", 0)
            elif model in ("dkvmn", "akt"):
                result = pa.run_pykt_model(model, config, "synth", 0, work / f"synth_fold{fold}", a.epochs)
            else:
                result = run_window_model(model, windows, device=a.device, max_epochs=a.epochs)
            record(a.out, "synthetic", model, fold, result)
            targets.add((result["scoring"]["n_targets"], result["scoring"]["n_positive"]))
            if len(targets) > 1:
                raise ValueError(f"fold {fold}: the models scored different targets (n_targets, n_positive): {sorted(targets)}")


# ---- report ---------------------------------------------------------------------------------------------------------------------
def no_repeat_auc(g: pd.DataFrame) -> pd.Series:
    """Per row, the test AUC on the targets that are not repeat rows of a multi-skill question (`scoring.auc_without_repeat_rows` in
    hyperparams_json); NaN where the dataset has no repeat rows or the row predates the field."""
    def one(h):
        try:
            return json.loads(h).get("scoring", {}).get("auc_without_repeat_rows")
        except (TypeError, ValueError):
            return None
    return pd.Series([one(h) for h in g["hyperparams_json"]], index=g.index, dtype=float)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Mean and sample standard deviation (ddof 1) over folds, per dataset and model."""
    rows = []
    for (dataset, model), g in df.groupby(["dataset", "model"], sort=False):
        row = {"dataset": dataset, "model": model, "n_folds": len(g)}
        for m in METRICS:
            row[f"{m}_mean"] = g[m].mean()
            row[f"{m}_std"] = g[m].std(ddof=1) if len(g) > 1 else float("nan")
        nr = no_repeat_auc(g)   # only datasets with multi-skill repeat rows have it
        row["auc_nr_mean"] = nr.mean() if nr.notna().all() else float("nan")
        row["auc_nr_std"] = nr.std(ddof=1) if nr.notna().all() and len(nr) > 1 else float("nan")
        row["params"] = int(round(g["params"].mean()))
        row["train_seconds_mean"] = g["train_seconds"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def _order(summary: pd.DataFrame) -> tuple[list[str], list[str]]:
    datasets = [d for d in DATASET_LABEL if d in set(summary["dataset"])] + sorted(set(summary["dataset"]) - set(DATASET_LABEL))
    models = [m for m in MODELS if m in set(summary["model"])]
    return datasets, models


def paper_table(summary: pd.DataFrame, digits: int = 4) -> str:
    """Markdown table: a row per model, a column per dataset and metric, mean +- std, the best per column in bold."""
    datasets, models = _order(summary)
    with_repeats = {d for d in datasets if summary[summary["dataset"] == d]["auc_nr_mean"].notna().any()} if "auc_nr_mean" in summary else set()
    # A dataset with multi-skill repeat rows leads with the AUC on the targets without them (the primary column); its
    # all-targets columns follow, marked with a dagger (see the footnote in NOTES).
    cols = []
    for d in datasets:
        if d in with_repeats:
            cols.append((d, "auc_nr"))
        cols.extend((d, m) for m in METRICS)
    lookup = {(r["dataset"], r["model"]): r for _, r in summary.iterrows()}
    best = {}
    for d, m in cols:
        vals = {mod: round(lookup[(d, mod)][f"{m}_mean"], digits) for mod in models if (d, mod) in lookup}
        if vals:
            best[(d, m)] = (min if m in LOWER_IS_BETTER else max)(vals.values())

    def title(d, m):
        label = DATASET_LABEL.get(d, d)
        if m == "auc_nr":
            return f"{label} AUC (no repeat rows)"
        name = m.upper() if m != "f1" else "F1"
        return f"{label} {name} (all targets)†" if m == "auc" and d in with_repeats else f"{label} {name}{'†' if d in with_repeats else ''}"

    header = ["Model"] + [title(d, m) for d, m in cols]
    lines = ["| " + " | ".join(header) + " |", "|---|" + "---|" * len(cols)]
    for mod in models:
        cells = [DISPLAY[mod]]
        for d, m in cols:
            r = lookup.get((d, mod))
            if r is None:
                cells.append("n/a")
                continue
            mean = round(r[f"{m}_mean"], digits)
            std = r[f"{m}_std"]
            if np.isnan(mean):
                cells.append("n/a")
                continue
            text = f"{mean:.{digits}f} ± {std:.{digits}f}" if not np.isnan(std) else f"{mean:.{digits}f}"
            cells.append(f"**{text}**" if mean == best[(d, m)] else text)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# categorical slots in the dataviz palette order (adjacent pairs validated for bars); the colour follows the model
MODEL_COLORS = {"bkt": "#2a78d6", "dkt": "#eb6834", "dkvmn": "#1baf7a", "sakt": "#eda100", "akt": "#e87ba4", "glasskt": "#008300"}


def plot_auc(summary: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    datasets, models = _order(summary)
    surface, ink, muted, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
    fig, ax = plt.subplots(figsize=(max(7.5, 2.6 * len(datasets) + 3), 4.8), dpi=150)
    fig.patch.set_facecolor(surface)
    ax.set_facecolor(surface)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(muted)
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=muted)
    width = 0.8 / len(models)
    lookup = {(r["dataset"], r["model"]): r for _, r in summary.iterrows()}
    for j, mod in enumerate(models):
        xs, ys, es = [], [], []
        for i, d in enumerate(datasets):
            r = lookup.get((d, mod))
            if r is None:
                continue
            xs.append(i - 0.4 + width * (j + 0.5))
            primary = not np.isnan(r["auc_nr_mean"]) if "auc_nr_mean" in r else False
            ys.append(r["auc_nr_mean"] if primary else r["auc_mean"])
            std = r["auc_nr_std"] if primary else r["auc_std"]
            es.append(0.0 if np.isnan(std) else std)
        ax.bar(xs, ys, width * 0.88, color=MODEL_COLORS[mod], label=DISPLAY[mod], yerr=es,
               error_kw={"ecolor": ink, "elinewidth": 1.2, "capsize": 3, "capthick": 1.2}, edgecolor=surface, linewidth=1.5, zorder=3)
    ax.set_xticks(range(len(datasets)))
    has_nr = {d for d in datasets if "auc_nr_mean" in summary and summary[summary["dataset"] == d]["auc_nr_mean"].notna().any()}
    def incomplete(d):   # why the dataset is incomplete: fewer than 5 folds for a model, a model not run, or "" when complete
        sub = summary[summary["dataset"] == d]
        if d == "synthetic":
            return ""
        return "partial folds" if (sub["n_folds"] < 5).any() else ("models not run" if len(sub) < len(models) else "")

    ax.set_xticklabels([DATASET_LABEL.get(d, d) + ("\n(no repeat rows)" if d in has_nr else "")
                        + (f"\nINCOMPLETE: {incomplete(d)}" if incomplete(d) else "") for d in datasets], color=ink)
    ax.set_ylabel("test AUC (mean over folds, error bars: std)", color=ink)
    shown = np.where(summary["dataset"].isin(has_nr) & summary["auc_nr_mean"].notna(), summary["auc_nr_mean"], summary["auc_mean"]) \
        if "auc_nr_mean" in summary else summary["auc_mean"].to_numpy()
    ax.set_ylim(max(0.0, float(np.min(shown)) - 0.08), min(1.0, float(np.max(shown)) + 0.05))
    ax.set_title("Next-step AUC by model and dataset", color=ink, loc="left", fontsize=11)
    ax.legend(frameon=False, ncol=min(6, len(models)), loc="upper center", bbox_to_anchor=(0.5, -0.1), labelcolor=ink)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=surface, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def repeat_shares(df: pd.DataFrame) -> dict[str, tuple[int, int]]:
    """Per dataset with multi-skill repeat rows: (repeat targets, all targets) of one fold. Empty for datasets without them."""
    out = {}
    for d, g in df.groupby("dataset"):
        s = json.loads(g.iloc[0]["hyperparams_json"]).get("scoring", {}) if len(g) else {}
        if s.get("n_repeat_rows"):
            out[d] = (int(s["n_repeat_rows"]), int(s["n_targets"]))
    return out


def incomplete_note(summary: pd.DataFrame, folds: int = 5) -> str:
    """One paragraph naming every non-synthetic dataset where a model has fewer than `folds` folds (or none), so a partial row is
    never mistaken for a finished one. "" when everything is complete."""
    datasets, models = _order(summary)
    parts = []
    for d in datasets:
        if d == "synthetic":
            continue
        sub = summary[summary["dataset"] == d].set_index("model")
        partial = [f"{DISPLAY[m]} {int(sub.loc[m, 'n_folds'])} of {folds}" for m in models if m in sub.index and sub.loc[m, "n_folds"] < folds]
        missing = [DISPLAY[m] for m in models if m not in sub.index]
        if partial or missing:
            text = f"{DATASET_LABEL.get(d, d)} is **incomplete**"
            text += f": folds run: {', '.join(partial)}" if partial else ""
            text += f"{'; ' if partial else ': '}not run: {', '.join(missing)}" if missing else ""
            tail = ("Its row is a partial result (with one fold there is no std), not a finished comparison." if partial
                    else "Only the models that were run are compared; the others are n/a.")
            parts.append(text + ". " + tail)
    return "\n" + " ".join(parts) + "\n" if parts else ""


NOTES = """Mean ± sample standard deviation over folds; the best mean in each column is bold (highest AUC, ACC, F1; lowest RMSE).
Every model ran with its defaults and nothing was tuned. In each dataset all models score the same targets (pyKT's rows, minus the
repeat rows of a chunk's first question, which a merged-step model cannot predict).

What the models see differs, as their published forms do:

- Synthetic: DKT, SAKT and GlassKT read the required-concept multi-hot; BKT, DKVMN and AKT (one row per step, via pyKT's
  format) read only the asked concept. Only GlassKT reads the logged difficulty and the steps since last practice.
- ASSISTments: GlassKT merges a multi-skill question into one multi-hot step and its prediction stands for each concept
  row. The pyKT models read the expanded rows.
- AKT runs at pyKT's default learning rate, 1e-5, which may leave it undertrained on a dataset this small.
{footnote}{incomplete}
Only the AUC is also reported without the repeat rows; ACC, F1 and RMSE are over all targets.
See ml/glasskt/README.md. ASSIST2017 was not run (it needs an access approval that was not granted).
"""

FOOTNOTE = """
† **All targets include repeat rows, which leak the answer.** pyKT expands a multi-skill question into one row per skill. On a
repeat row the pyKT neural models (DKT, DKVMN, SAKT, AKT) can read the same question's answer from the row before it, so those
rows are easy for them and flatter their all-targets numbers. {share} The primary column, "AUC (no repeat rows)", scores only the
targets none of the models can shortcut, so it is the one to compare. GlassKT merges the expanded rows back into one step and BKT
keeps a separate state per skill, so neither sees a repeat row's answer and their two AUCs barely change.
"""


def cmd_report(a) -> None:
    df = pd.read_csv(a.results)
    summary = summarise(df)
    summary.round(6).to_csv(a.summary, index=False)
    table = paper_table(summary)
    shares = repeat_shares(df)
    share = " ".join(f"On {DATASET_LABEL.get(d, d)}, {n:,} of the {t:,} scored targets ({n / t:.0%}) are repeat rows." for d, (n, t) in shares.items())
    footnote = FOOTNOTE.format(share=share) if shares else ""
    Path(a.table).write_text(f"# Baselines: next-step prediction, concept level\n\n{table}\n\n{NOTES.format(footnote=footnote, incomplete=incomplete_note(summary))}", encoding="utf-8")
    plot_auc(summary, Path(a.figure))
    print(table)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth")
    s.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    s.add_argument("--fold", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    s.add_argument("--out", default=DEFAULT_OUT)
    s.add_argument("--epochs", type=int, default=None, help="cap on training epochs (default: each model's own default)")
    s.add_argument("--device", default="cpu", help="device for the models trained with our loop (cpu, cuda)")
    s.add_argument("--work-dir", default="results/tmp/baselines")
    s.add_argument("--data", default="data/synth_15c.csv")
    s.add_argument("--folds", default="data/folds.json")
    r = sub.add_parser("report")
    r.add_argument("--results", default="results/baselines.csv")
    r.add_argument("--summary", default="results/baselines_summary.csv")
    r.add_argument("--table", default="results/baselines_table.md")
    r.add_argument("--figure", default="figures/baselines_auc.png")
    a = ap.parse_args(argv)
    if a.cmd == "synth" and a.out == DEFAULT_OUT and a.epochs:
        ap.error(f"--epochs is for test runs: pass an --out other than {DEFAULT_OUT}")
    {"synth": cmd_synth, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

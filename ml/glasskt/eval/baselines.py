"""The handbook metrics table: BKT, DKT, DKVMN, SAKT, AKT and GlassKT on synthetic and ASSISTments data.

    python eval/baselines.py synth  [--data data/synth_15c.csv] [--folds data/folds.json] [--models ...] [--fold 0 1 2 3 4]
    python eval/baselines.py assist --dataset assist2009 --raw data/raw/assist2009/skill_builder_data_corrected_collapsed.csv \\
                                    [--work-dir results/tmp/assist2009] [--subsample 0.02] [--fold 0] [--epochs 1]
    python eval/baselines.py report [--results results/baselines.csv]

`synth` and `assist` append one row per (dataset, model, fold) to results/baselines.csv as soon as it finishes
and skip rows that already exist, so an interrupted run resumes. Nothing is tuned: every model runs with its
defaults (recorded in the hyperparams_json column). `report` writes results/baselines_summary.csv (mean and
sample standard deviation over folds), results/baselines_table.md and figures/baselines_auc.png.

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
DATASET_LABEL = {"synthetic": "Synthetic", "assist2009": "ASSIST2009", "assist2017": "ASSIST2017"}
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


def cmd_assist(a) -> None:
    from glasskt import pykt_adapter as pa

    work = Path(a.work_dir or f"results/tmp/{a.dataset}")
    config_path = pa.preprocess_assist(a.dataset, a.raw, work, a.subsample)
    cfg = pa.load_config(config_path, a.dataset)
    log(f"{a.dataset}: {cfg['num_c']} concepts, {cfg['num_q']} questions, folds {cfg['folds']}, maxlen {cfg['maxlen']}")
    done = done_keys(a.out)
    for fold in a.fold:
        todo = [m for m in a.models if (a.dataset, m, fold) not in done]
        for model in todo:
            if model == "bkt":
                result = pa.run_bkt(config_path, a.dataset, fold)
            elif model == "glasskt":
                result = pa.run_glasskt_on_pykt(cfg, fold, device=a.device, epochs=a.epochs)
            else:
                result = pa.run_pykt_model(model, config_path, a.dataset, fold, work, a.epochs)
            record(a.out, a.dataset, model, fold, result)


# ---- report ---------------------------------------------------------------------------------------------------------------------
def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Mean and sample standard deviation (ddof 1) over folds, per dataset and model."""
    rows = []
    for (dataset, model), g in df.groupby(["dataset", "model"], sort=False):
        row = {"dataset": dataset, "model": model, "n_folds": len(g)}
        for m in METRICS:
            row[f"{m}_mean"] = g[m].mean()
            row[f"{m}_std"] = g[m].std(ddof=1) if len(g) > 1 else float("nan")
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
    cols = [(d, m) for d in datasets for m in METRICS]
    lookup = {(r["dataset"], r["model"]): r for _, r in summary.iterrows()}
    best = {}
    for d, m in cols:
        vals = {mod: round(lookup[(d, mod)][f"{m}_mean"], digits) for mod in models if (d, mod) in lookup}
        if vals:
            best[(d, m)] = (min if m in LOWER_IS_BETTER else max)(vals.values())
    header = ["Model"] + [f"{DATASET_LABEL.get(d, d)} {m.upper() if m != 'f1' else 'F1'}" for d, m in cols]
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
            ys.append(r["auc_mean"])
            es.append(0.0 if np.isnan(r["auc_std"]) else r["auc_std"])
        ax.bar(xs, ys, width * 0.88, color=MODEL_COLORS[mod], label=DISPLAY[mod], yerr=es,
               error_kw={"ecolor": ink, "elinewidth": 1.2, "capsize": 3, "capthick": 1.2}, edgecolor=surface, linewidth=1.5, zorder=3)
    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels([DATASET_LABEL.get(d, d) for d in datasets], color=ink)
    ax.set_ylabel("test AUC (mean over folds, error bars: std)", color=ink)
    lo = max(0.0, float(summary["auc_mean"].min()) - 0.08)
    ax.set_ylim(lo, min(1.0, float(summary["auc_mean"].max()) + 0.05))
    ax.set_title("Next-step AUC by model and dataset", color=ink, loc="left", fontsize=11)
    ax.legend(frameon=False, ncol=min(6, len(models)), loc="upper center", bbox_to_anchor=(0.5, -0.1), labelcolor=ink)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=surface, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def without_repeats_table(df: pd.DataFrame, digits: int = 4) -> str:
    """Test AUC without the repeat rows of multi-skill questions, for the datasets that have them. "" if none do."""
    scoring = df["hyperparams_json"].map(lambda h: json.loads(h).get("scoring", {}))
    rows = df.assign(auc_nr=scoring.map(lambda s: s.get("auc_without_repeat_rows"))).dropna(subset=["auc_nr"])
    if rows.empty:
        return ""
    datasets = [d for d in DATASET_LABEL if d in set(rows["dataset"])]
    lines = ["| Model | " + " | ".join(DATASET_LABEL[d] for d in datasets) + " |", "|---|" + "---|" * len(datasets)]
    for mod in [m for m in MODELS if m in set(rows["model"])]:
        cells = []
        for d in datasets:
            vals = rows[(rows["dataset"] == d) & (rows["model"] == mod)]["auc_nr"]
            cells.append(f"{vals.mean():.{digits}f}" if len(vals) else "n/a")
        lines.append(f"| {DISPLAY[mod]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


NOTES = """Mean ± sample standard deviation over folds; the best mean in each column is bold (highest AUC, ACC, F1; lowest RMSE).
Every model ran with its defaults and nothing was tuned. In each dataset all models score the same targets.

What the models see differs, as their published forms do:

- Synthetic: DKT, SAKT and GlassKT read the required-concept multi-hot; BKT, DKVMN and AKT (one row per step, via pyKT's
  format) read only the asked concept. Only GlassKT reads the logged difficulty and the steps since last practice.
- ASSISTments: GlassKT merges a multi-skill question into one multi-hot step and its prediction stands for each concept
  row. The pyKT models read the expanded rows, so on a repeat row they can see the same question's answer through the
  row before it, which flatters them. See the second table.
- AKT runs at pyKT's default learning rate, 1e-5, which may leave it undertrained on a dataset this small.

See ml/glasskt/README.md.
"""


def cmd_report(a) -> None:
    df = pd.read_csv(a.results)
    summary = summarise(df)
    summary.round(6).to_csv(a.summary, index=False)
    table = paper_table(summary)
    second = without_repeats_table(df)
    second = f"\n## Test AUC without the repeat rows of multi-skill questions\n\n{second}\n" if second else ""
    Path(a.table).write_text(f"# Baselines: next-step prediction, concept level\n\n{table}\n\n{NOTES}{second}", encoding="utf-8")
    plot_auc(summary, Path(a.figure))
    print(table)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("synth", "assist"):
        p = sub.add_parser(name)
        p.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
        p.add_argument("--fold", nargs="+", type=int, default=[0, 1, 2, 3, 4])
        p.add_argument("--out", default=DEFAULT_OUT)
        p.add_argument("--epochs", type=int, default=None, help="cap on training epochs (default: each model's own default)")
        p.add_argument("--device", default="cpu", help="device for the models trained with our loop (cpu, cuda)")
        p.add_argument("--work-dir", default="results/tmp/baselines" if name == "synth" else None)
    s = sub.choices["synth"]
    s.add_argument("--data", default="data/synth_15c.csv")
    s.add_argument("--folds", default="data/folds.json")
    s = sub.choices["assist"]
    s.add_argument("--dataset", required=True, choices=["assist2009", "assist2017"])
    s.add_argument("--raw", required=True, help="the raw CSV (data/raw/<dataset>/..., gitignored)")
    s.add_argument("--subsample", type=float, default=None, help="keep this fraction of the users (smoke tests only)")
    r = sub.add_parser("report")
    r.add_argument("--results", default="results/baselines.csv")
    r.add_argument("--summary", default="results/baselines_summary.csv")
    r.add_argument("--table", default="results/baselines_table.md")
    r.add_argument("--figure", default="figures/baselines_auc.png")
    a = ap.parse_args(argv)
    if a.cmd != "report" and a.out == DEFAULT_OUT and (a.epochs or getattr(a, "subsample", None)):
        ap.error(f"--epochs and --subsample are for test runs: pass an --out other than {DEFAULT_OUT}")
    {"synth": cmd_synth, "assist": cmd_assist, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

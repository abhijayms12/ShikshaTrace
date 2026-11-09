"""Run the ASSISTments half of the baselines table (BKT, DKT, DKVMN, SAKT, AKT, GlassKT), locally or on Colab. One code path.

    python scripts/run_assist_baselines.py --dataset assist2009                       # all 6 models x 5 folds
    python scripts/run_assist_baselines.py --dataset assist2015 --fold 0 --model dkt akt
    python scripts/run_assist_baselines.py --dataset assist2009 --smoke               # 2% of the users, fold 0, 1 epoch

Rows are appended to results/baselines.csv as each (dataset, model, fold) finishes and finished ones are skipped, so an
interrupted run resumes. Nothing is tuned: every model runs with its defaults, recorded in `hyperparams_json`.

* Each (model, fold) runs in its own process, watched for memory (`--mem-limit-mb`): DKVMN at pyKT's batch size 256 needs about 6 GB.
  The first step, preprocessing, is also its own process.
* The processed data lives in data/processed/<dataset> (gitignored), one fresh directory per dataset and settings. A smoke run uses
  data/processed/<dataset>_smoke and results/tmp/smoke_baselines.csv, deletes what a previous smoke run left, and never touches the
  full-run files. A directory built with other settings (other subsample, other raw file) is rebuilt, never reused.
* Every pyKT model is cross-checked against pyKT's own `wandb_predict.py` (`auc_pykt` column); a gap above 0.001 fails the run.
* The Mac is kept awake with `caffeinate` for the length of the run. Device: CUDA, else Apple MPS, else CPU (`--device`).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from glasskt.baselines import DISPLAY, MODELS, append_result, done_keys  # noqa: E402

RAW_NAMES = {"assist2009": "skill_builder_data_corrected_collapsed.csv", "assist2015": "2015_100_skill_builders_main_problems.csv", "assist2017": "anonymized_full_release_competition_dataset.csv"}
FULL_OUT, SMOKE_OUT = "results/baselines.csv", "results/tmp/smoke_baselines.csv"
SMOKE_SUBSAMPLE = 0.02


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def paths(a) -> dict:
    tag = "_smoke" if a.smoke else ""
    return {"raw": Path(a.raw or ROOT / "data" / "raw" / a.dataset / RAW_NAMES[a.dataset]),
            "work": Path(a.processed_dir or ROOT / "data" / "processed" / f"{a.dataset}{tag}"),
            "out": Path(a.out or ROOT / (SMOKE_OUT if a.smoke else FULL_OUT))}


def prepare(a) -> Path:
    """Build (or reuse, if made with exactly these settings) the processed data; raises if data_config.json does not cover the data."""
    from glasskt import pykt_adapter as pa

    p = paths(a)
    if not p["raw"].exists():
        sys.exit(f"raw file not found: {p['raw']}\nExpected data/raw/{a.dataset}/{RAW_NAMES[a.dataset]} (see README, 'Baselines').")
    t0 = time.time()
    config_path = pa.preprocess_assist(a.dataset, p["raw"], p["work"], SMOKE_SUBSAMPLE if a.smoke else None)
    report = json.loads((p["work"] / pa.MANIFEST).read_text())["index_report"]
    cfg = pa.load_config(config_path, a.dataset)
    log(f"{a.dataset}{' (smoke)' if a.smoke else ''}: processed data in {p['work']} ({time.time() - t0:.0f}s). num_c {cfg['num_c']}, "
        f"num_q {cfg['num_q']}, max concept id over all splits {report['max_concept_id']}, maxlen {cfg['maxlen']}, folds {cfg['folds']}, "
        f"multi-skill repeat rows (train+valid, test): {report.get('repeat_rows', 'not recorded')}")
    return config_path


def check_same_targets(out: Path, dataset: str, fold: int, scoring: dict) -> None:
    """Every model of a (dataset, fold) must have been scored on the same targets."""
    import pandas as pd

    df = pd.read_csv(out)
    df = df[(df["dataset"] == dataset) & (df["fold"] == fold)]
    seen = {(json.loads(h)["scoring"]["n_targets"], json.loads(h)["scoring"]["n_positive"]) for h in df["hyperparams_json"]}
    if len(seen) > 1:
        raise ValueError(f"{dataset} fold {fold}: the models scored different targets (n_targets, n_positive): {sorted(seen)}")


def run_one(a, model: str, fold: int) -> None:
    from glasskt import pykt_adapter as pa

    p = paths(a)
    config_path = prepare(a)
    cfg = pa.load_config(config_path, a.dataset)
    device = pa.resolve_device(a.device)
    if a.device == "auto" and device == "mps" and model in CPU_ON_MAC:
        device = "cpu"   # at pyKT's batch size 256 these need more than 10 GiB of Metal memory (measured: out of memory); on the CPU about 9 GB
    epochs = a.epochs if a.epochs else (1 if a.smoke else None)
    log(f"{a.dataset} {model} fold {fold}: device {device}, epochs {epochs or 'default'}")
    t0 = time.time()
    if model == "bkt":
        result = pa.run_bkt(config_path, a.dataset, fold)
        device = "cpu"
    elif model == "glasskt":
        result = pa.run_glasskt_on_pykt(cfg, fold, device=device, epochs=epochs)
    else:
        result = pa.run_pykt_model(model, config_path, a.dataset, fold, p["work"], epochs, device=device)
    wall = round(time.time() - t0, 1)
    result["hyperparams"].update({"device": device, "wall_seconds": wall, "smoke": bool(a.smoke), "torch": __import__("torch").__version__})
    append_result(p["out"], a.dataset, model, fold, result, {**result["hyperparams"], "scoring": result["scoring"]})
    check_same_targets(p["out"], a.dataset, fold, result["scoring"])
    ref = f", pyKT's own {result['auc_pykt']:.4f}" if result.get("auc_pykt") is not None else ""
    log(f"{a.dataset} {model} fold {fold}: auc {result['auc']:.4f}{ref} acc {result['acc']:.4f} f1 {result['f1']:.4f} rmse {result['rmse']:.4f} "
        f"({result['params']} params, train {result['train_seconds']}s, wall {wall}s)")


# ---- the driver: one watched process per step -----------------------------------------------------------------------------------
def tree_rss_mb(pgid: int) -> float:
    out = subprocess.run(["ps", "-A", "-o", "pgid=,rss="], capture_output=True, text=True).stdout
    return sum(int(r.split()[1]) for r in out.splitlines() if r.split() and int(r.split()[0]) == pgid) / 1024


CPU_ON_MAC = ("dkvmn", "akt")    # DKVMN (7.1 GiB cap) and AKT (10 GiB cap) ran out of Metal memory at pyKT's batch size; on the CPU: 8.9 and 8.8 GB, 46 and 61 s/epoch
MPS_CAP = {}
MPS_CAP_DEFAULT = (0.6, 0.5)     # (high, low) share of Metal's working set: an error, not a crash, if a model wants more


def run_watched(cmd: list[str], limit_mb: int, label: str, mps_cap: tuple[float, float] = MPS_CAP_DEFAULT) -> int:
    """Run `cmd` in its own process group; kill the group if its memory passes `limit_mb`. Returns the exit code."""
    env = {**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "1", "PYTORCH_MPS_HIGH_WATERMARK_RATIO": str(mps_cap[0]),
           "PYTORCH_MPS_LOW_WATERMARK_RATIO": str(mps_cap[1])}   # cap Metal allocations: an error, not a crash, if a model wants too much
    proc = subprocess.Popen(cmd, start_new_session=True, env=env, cwd=ROOT)
    peak = 0.0
    while proc.poll() is None:
        rss = tree_rss_mb(proc.pid)
        peak = max(peak, rss)
        if rss > limit_mb:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            log(f"{label}: KILLED, memory {rss:.0f} MB passed the {limit_mb} MB limit")
            return 137
        time.sleep(1.0)
    log(f"{label}: exit {proc.returncode}, peak memory {peak:.0f} MB")
    return proc.returncode


def drive(a) -> None:
    if shutil.which("caffeinate") and not a.no_caffeinate:   # no idle or AC-power sleep while this process lives
        subprocess.Popen(["caffeinate", "-i", "-s", "-w", str(os.getpid())])
    p = paths(a)
    if a.smoke:   # a smoke run starts from nothing: no processed files, data_config.json or results of an earlier smoke run
        from glasskt import pykt_adapter as pa

        pa.clear_processed(p["work"], RAW_NAMES[a.dataset])
        if a.out is None:   # the default smoke file is always rebuilt; a file named with --out (the notebook's, one call per model) is kept
            p["out"].unlink(missing_ok=True)
    base = [sys.executable, "-W", "ignore", str(Path(__file__).resolve()), "--dataset", a.dataset, "--device", a.device]
    base += ["--smoke"] if a.smoke else []
    base += ["--raw", str(a.raw)] if a.raw else []
    base += ["--processed-dir", str(a.processed_dir)] if a.processed_dir else []
    base += ["--out", str(a.out)] if a.out else []
    base += ["--epochs", str(a.epochs)] if a.epochs else []
    t_start = time.time()
    rc = run_watched(base + ["--prepare-only"], a.mem_limit_mb, f"{a.dataset} preprocessing")
    if rc:
        sys.exit(rc)
    walls: list[float] = []
    for fold in a.fold:
        done = done_keys(p["out"]) if p["out"].exists() else set()
        for model in a.model:
            if (a.dataset, model, fold) in done:
                log(f"{a.dataset} {model} fold {fold}: already in {p['out'].name}, skipped")
                continue
            t0 = time.time()
            rc = run_watched(base + ["--model", model, "--fold", str(fold), "--in-process"], a.mem_limit_mb, f"{a.dataset} {model} fold {fold}",
                             MPS_CAP.get(model, MPS_CAP_DEFAULT))
            if rc:
                sys.exit(f"{a.dataset} {model} fold {fold} failed (exit {rc}); stopping. Fix it and rerun: finished rows are kept.")
            walls.append(time.time() - t0)
    log(f"{a.dataset}: {len(walls)} runs in {(time.time() - t_start) / 3600:.2f} h wall time (including preprocessing)")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(RAW_NAMES))
    ap.add_argument("--model", nargs="+", default=list(MODELS), choices=MODELS, help=f"default: all ({', '.join(MODELS)})")
    ap.add_argument("--fold", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--smoke", action="store_true", help=f"{SMOKE_SUBSAMPLE:.0%} of the users, 1 epoch, separate directories and results file")
    ap.add_argument("--device", default="auto", help="auto (CUDA, else MPS, else CPU), cpu, mps or cuda")
    ap.add_argument("--epochs", type=int, default=None, help="cap on epochs; only for tests (it changes the models), so full runs refuse it")
    ap.add_argument("--raw", default=None, help=f"the raw CSV (default data/raw/<dataset>/<pyKT's file name>)")
    ap.add_argument("--processed-dir", default=None, help="default data/processed/<dataset> (<dataset>_smoke for a smoke run)")
    ap.add_argument("--out", default=None, help=f"results file (default {FULL_OUT}; {SMOKE_OUT} for a smoke run)")
    ap.add_argument("--mem-limit-mb", type=int, default=11000,
                    help="kill a step that passes this much memory (default 11000; DKVMN on the CPU peaked at 8.9 GB on ASSIST2009)")
    ap.add_argument("--no-caffeinate", action="store_true")
    ap.add_argument("--prepare-only", action="store_true", help=argparse.SUPPRESS)   # internal: the preprocessing step
    ap.add_argument("--in-process", action="store_true", help=argparse.SUPPRESS)     # internal: run one (model, fold) here
    a = ap.parse_args(argv)
    if a.epochs and not a.smoke:
        ap.error("--epochs is for --smoke runs: a full run uses each model's own epoch limit")
    if a.prepare_only:
        prepare(a)
    elif a.in_process:
        if len(a.model) != 1 or len(a.fold) != 1:
            ap.error("--in-process runs exactly one model and one fold")
        run_one(a, a.model[0], a.fold[0])
    else:
        drive(a)


if __name__ == "__main__":
    main()

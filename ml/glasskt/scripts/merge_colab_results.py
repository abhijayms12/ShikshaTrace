"""Validate a results CSV produced on Colab, then merge its rows into results/baselines.csv.

    python scripts/merge_colab_results.py colab_assist2015.csv [--results results/baselines.csv] [--dry-run]

Nothing is merged unless every row passes. The checks, each reported with the row it concerns:

* the file has the results columns, known datasets and models, folds 0 to 4, finite metrics, a positive parameter count;
* no (dataset, model, fold) appears twice in the Colab file;
* a key already in results/baselines.csv is an error unless the row is identical (then it is skipped as already merged);
* the scored targets (n_targets, n_positive, n_repeat_rows) of every row equal those of the local rows of the same (dataset, fold): the local
  run of that fold has to exist, because it is what the Colab models must be scored against;
* every pyKT model (DKT, DKVMN, SAKT, AKT) has `auc_pykt`, and our AUC agrees with it within 0.001. A dataset with multi-skill repeat rows
  scores the shared targets, which leave out the first-question repeat rows, so there the strict check is our scorer on all the rows pyKT
  scores against pyKT's own (`scorer_vs_pykt_all_rows`), and the gap on the shared targets is only reported.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from glasskt.baselines import MODELS, RESULT_FIELDS, _migrate_header  # noqa: E402

DATASETS = ("synthetic", "assist2009", "assist2015", "assist2017")
PYKT_MODELS = ("dkt", "dkvmn", "sakt", "akt")
TOLERANCE = 1e-3


def read_rows(path: Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def key(row: dict) -> tuple[str, str, int]:
    return row["dataset"], row["model"], int(row["fold"])


def scoring(row: dict) -> dict:
    return json.loads(row["hyperparams_json"]).get("scoring", {})


def targets(row: dict) -> tuple:
    s = scoring(row)
    return s.get("n_targets"), s.get("n_positive"), s.get("n_repeat_rows", 0)


def validate(colab: list[dict], local: list[dict], tolerance: float = TOLERANCE) -> tuple[list[str], list[dict], list[str]]:
    """(problems, rows to merge, notes). `problems` is empty exactly when the file may be merged."""
    problems: list[str] = []
    notes: list[str] = []
    new: list[dict] = []
    local_by_key = {key(r): r for r in local}
    local_targets: dict[tuple[str, int], set] = {}
    for r in local:
        local_targets.setdefault((r["dataset"], int(r["fold"])), set()).add(targets(r))
    seen: set = set()
    for i, row in enumerate(colab, start=2):                      # line 1 is the header
        try:
            k = key(row)
        except (KeyError, ValueError, TypeError):
            problems.append(f"line {i}: unreadable dataset, model or fold")
            continue
        where = f"line {i} {k[0]} {k[1]} fold {k[2]}"
        if k[0] not in DATASETS or k[1] not in MODELS or not 0 <= k[2] <= 4:
            problems.append(f"{where}: unknown dataset or model, or a fold outside 0 to 4")
            continue
        if k in seen:
            problems.append(f"{where}: duplicate (dataset, model, fold) in the Colab file")
            continue
        seen.add(k)
        try:
            metrics = [float(row[m]) for m in ("auc", "acc", "f1", "rmse")]
            params = int(float(row["params"]))
            json.loads(row["hyperparams_json"])
        except (KeyError, ValueError, TypeError):
            problems.append(f"{where}: a metric, params or hyperparams_json cannot be read")
            continue
        if not all(math.isfinite(m) for m in metrics) or not all(0.0 <= m <= 1.0 for m in metrics) or params <= 0:
            problems.append(f"{where}: metrics outside 0 to 1 or not finite, or no parameters")
            continue
        if k in local_by_key:
            if all(local_by_key[k].get(c, "") == row.get(c, "") for c in RESULT_FIELDS):
                notes.append(f"{where}: already in the results file, identical, skipped")
            else:
                problems.append(f"{where}: already in the results file with different values (not overwriting)")
            continue
        expected = local_targets.get((k[0], k[2]))
        if not expected:
            problems.append(f"{where}: no local run of this dataset and fold to compare the scored targets with")
        elif len(expected) > 1:
            problems.append(f"{where}: the local rows of this dataset and fold disagree on the scored targets {sorted(expected)}")
        elif targets(row) != next(iter(expected)):
            problems.append(f"{where}: scored targets (n_targets, n_positive, n_repeat_rows) {targets(row)} differ from the local run's {next(iter(expected))}")
        if k[1] in PYKT_MODELS:
            if row.get("auc_pykt", "") in ("", None):
                problems.append(f"{where}: a pyKT model without auc_pykt (the cross-check did not run)")
            else:
                gap = abs(float(row["auc"]) - float(row["auc_pykt"]))
                if targets(row)[2]:   # repeat rows: the shared targets differ from pyKT's rows by design
                    strict = (json.loads(row["hyperparams_json"]).get("pykt_crosscheck") or {}).get("scorer_vs_pykt_all_rows")
                    if strict is None or float(strict) > tolerance:
                        problems.append(f"{where}: our scorer on all rows pyKT scores differs from pyKT's own AUC by {strict} (limit {tolerance})")
                    notes.append(f"{where}: auc {float(row['auc']):.6f} vs auc_pykt {float(row['auc_pykt']):.6f} (gap {gap:.5f}; repeat rows, scorer check {strict})")
                elif gap >= tolerance:
                    problems.append(f"{where}: auc {float(row['auc']):.6f} and auc_pykt {float(row['auc_pykt']):.6f} differ by {gap:.6f} (limit {tolerance})")
        new.append(row)
    return problems, new, notes


def merge(colab_path: Path, results_path: Path, dry_run: bool = False) -> int:
    colab = read_rows(colab_path)
    if colab and list(colab[0].keys()) != RESULT_FIELDS:
        print(f"{colab_path}: columns {list(colab[0].keys())} are not the results columns {RESULT_FIELDS}", file=sys.stderr)
        return 1
    results_path = Path(results_path)
    _migrate_header(results_path)
    local = read_rows(results_path) if results_path.exists() else []
    problems, new, notes = validate(colab, local)
    for n in notes:
        print("note:", n)
    if problems:
        print(f"\n{len(problems)} problem(s); nothing merged:", file=sys.stderr)
        for p in problems:
            print("  -", p, file=sys.stderr)
        return 1
    print(f"{len(colab)} Colab rows read, {len(new)} valid and new, {len(colab) - len(new)} already present.")
    if dry_run or not new:
        print("dry run: nothing written" if dry_run else "nothing to merge")
        return 0
    with results_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        w.writerows({c: r.get(c, "") for c in RESULT_FIELDS} for r in new)
    print(f"merged {len(new)} rows into {results_path}:")
    for r in new:
        print(f"  {r['dataset']} {r['model']} fold {r['fold']}: auc {float(r['auc']):.4f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("colab_csv", help="the CSV downloaded from Colab (results/colab_<dataset>.csv)")
    ap.add_argument("--results", default=str(ROOT / "results" / "baselines.csv"))
    ap.add_argument("--dry-run", action="store_true", help="validate only")
    a = ap.parse_args(argv)
    return merge(Path(a.colab_csv), Path(a.results), a.dry_run)


if __name__ == "__main__":
    sys.exit(main())

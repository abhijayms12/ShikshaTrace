"""Inference latency of GlassKTEngine.update_and_diagnose (CPU, one thread, history of 50).

    python eval/benchmark.py [--calls 1000] [--seed 42] [--out results/engine_latency.json]

1,000 calls by default: half wrong answers (the attribution path) and half right answers
(the forward-only path), each with 50 verified steps of history. Prints P50/P95/P99 per path and
exits 1 if either P95 is over the 10 ms target (CLAUDE.md, Performance).
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from glasskt import GlassKTEngine
from glasskt.constants import HISTORY_LIMIT, SEED

TARGET_P95_MS = 10.0
WARMUP = 50


def make_cases(n_calls: int, seed: int) -> list[tuple[list[dict], dict]]:
    """(history of 50 verified steps, new interaction). Calls alternate wrong, right, wrong, ..."""
    rng = np.random.default_rng(seed)
    cases = []
    for i in range(n_calls):
        history = []
        for t in range(HISTORY_LIMIT):
            c = int(rng.integers(15))
            required = [c] + ([int(rng.integers(15))] if rng.random() < 0.3 else [])
            history.append({"concept_id": c, "required_concept_ids": required, "correct": int(rng.random() < 0.6),
                            "difficulty": float(rng.uniform(-1, 1)), "steps_since_last": int(rng.integers(0, 12))})
        c = int(rng.integers(15))
        new = {"concept_id": c, "required_concept_ids": [c], "correct": 0 if i % 2 == 0 else 1,
               "difficulty": float(rng.uniform(-1, 1))}  # steps_since_last left out: derived, as in production
        cases.append((history, new))
    return cases


def percentiles(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {"n": len(ms), "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)), "max_ms": float(a.max()), "mean_ms": float(a.mean())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--calls", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default="results/engine_latency.json")
    args = ap.parse_args(argv)

    engine = GlassKTEngine()
    cases = make_cases(args.calls, args.seed)
    for history, new in cases[:WARMUP]:  # not timed
        engine.update_and_diagnose(history, new)

    forward, attribution = [], []
    for history, new in cases:
        start = time.perf_counter_ns()
        out = engine.update_and_diagnose(history, new)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        assert len(out["history"]) == HISTORY_LIMIT
        (attribution if new["correct"] == 0 else forward).append(elapsed)

    report = {
        "target_p95_ms": TARGET_P95_MS,
        "history_length": HISTORY_LIMIT,
        "threads": torch.get_num_threads(),
        "forward_only": percentiles(forward),
        "attribution": percentiles(attribution),
        "machine": {"platform": platform.platform(), "processor": platform.processor(),
                    "python": platform.python_version(), "torch": torch.__version__},
    }
    report["pass"] = all(report[k]["p95_ms"] < TARGET_P95_MS for k in ("forward_only", "attribution"))

    print(f"{'path':<14}{'n':>6}{'P50 ms':>9}{'P95 ms':>9}{'P99 ms':>9}{'max ms':>9}")
    for key, label in (("forward_only", "forward-only"), ("attribution", "attribution")):
        r = report[key]
        print(f"{label:<14}{r['n']:>6}{r['p50_ms']:>9.2f}{r['p95_ms']:>9.2f}{r['p99_ms']:>9.2f}{r['max_ms']:>9.2f}")
    print(f"target P95 < {TARGET_P95_MS:.0f} ms: {'PASS' if report['pass'] else 'FAIL'}"
          f" (history {HISTORY_LIMIT}, {report['threads']} thread, {report['machine']['platform']})")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())

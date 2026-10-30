"""eval/recency_diag.py: the recency heuristic, the fair baseline, the new event fields, and a tiny end-to-end run."""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from glasskt import GlassKTEngine, load_qmatrix
from glasskt.inference import DEFAULT_WEIGHTS
from glasskt.synth import generate, write_csv, write_folds

EVAL = Path(__file__).resolve().parents[1] / "eval"
sys.path.insert(0, str(EVAL))
spec = importlib.util.spec_from_file_location("recency_diag", EVAL / "recency_diag.py")
rd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rd)
diag = rd.diag
QM = load_qmatrix()


def event(asked, required, gaps, candidates=None):
    gap = np.full(15, np.inf)
    for c, g in gaps.items():
        gap[c] = g
    return {"asked": asked, "required": required, "gap_before": gap, "truth": asked,
            "candidates": candidates or QM.candidate_ids(asked, required)}


def test_depth_map():
    e = event(8, [8, 7], {})
    d = rd.depth_map(e, QM)
    assert d[8] == 0 and d[7] == 0 and d[6] == 1 and d[5] == 1       # 7 is required too (depth 0); 6 and 5 are direct prerequisites of 8 / 7
    assert rd.depth_map(event(9, [9], {}), QM) == {9: 0, 7: 1, 8: 1, 5: 2, 6: 2}


def test_recency_pick_rules():
    # asked 8 (candidates 8, then its prerequisites 6, 7, 5)
    assert rd.recency_pick(event(8, [8], {8: 1, 7: 5, 6: 9, 5: 3}), QM) == 6          # the longest finite gap
    assert rd.recency_pick(event(8, [8], {8: 40, 7: 5, 6: 9, 5: 3}), QM) == 8         # the asked concept itself can be the stalest
    assert rd.recency_pick(event(8, [8], {8: 1, 7: 5, 6: 9}), QM) == 5                # never practised beats any finite gap
    # ties: never practised 5 (depth 2) and 6, 7 (depth 1): the deeper prerequisite wins
    assert rd.recency_pick(event(8, [8], {8: 1}), QM) == 5
    assert rd.recency_pick(event(8, [8], {8: 3, 7: 3, 6: 3, 5: 3}), QM) == 5          # equal finite gaps: deeper first
    # equal depth and gap: the lower id
    assert rd.recency_pick(event(8, [8], {8: 1, 5: 2}), QM) == 6                       # 6 and 7 never practised, both depth 1: lower id 6
    # a single candidate is always blamed
    assert rd.recency_pick(event(0, [0], {0: 7}), QM) == 0


def test_recency_proxy_orders_by_recency():
    e = event(8, [8], {8: 1, 7: 5, 6: 600})
    p = rd.recency_proxy(e)
    assert p[8] > p[7] > p[6] and p[6] == pytest.approx(p[5])                          # 600 is capped at 500, same as never
    assert p[8] == pytest.approx(-np.log1p(1))


def test_rmse_rows_fair_baseline_is_the_student_accuracy():
    true = np.array([0.2] * 5 + [0.8] * 10)
    e = {"mastery": [0.5] * 15, "true_after": true, "fair_acc": 0.6}
    r = rd.rmse_rows([e])
    assert r["model"] == pytest.approx(np.sqrt(np.mean((true - 0.5) ** 2)))
    assert r["fair_student_mean"] == pytest.approx(np.sqrt(np.mean((true - 0.6) ** 2)))
    assert r["oracle_student_mean"] == pytest.approx(true.std())
    assert r["constant_0.5"] == r["model"]


def test_collect_records_gaps_required_and_fair_accuracy():
    n = 15
    def row(step, concept, correct, bottleneck=-1):
        return {"student_id": 0, "group": "low", "concept_id": concept, "required_concept_ids": json.dumps([concept]), "correct": correct,
                "difficulty_logged": 0.0, "true_bottleneck": bottleneck, "true_mastery": json.dumps([0.5] * n)}
    df = pd.DataFrame([row(0, 0, 1), row(1, 1, 1), row(2, 0, 1), row(3, 2, -1), row(4, 2, 0, bottleneck=2)])
    events, steps, counts = diag.collect(GlassKTEngine(), df, {0})
    assert len(steps) == 4 and counts["wrong_answers"] == 1 and len(events) == 1
    e = events[0]
    assert e["required"] == [2] and e["asked"] == 2
    assert e["gap_before"][0] == 1 and e["gap_before"][1] == 2 and np.isinf(e["gap_before"][2])   # the -1 step does not count
    assert e["fair_acc"] == pytest.approx((3 + 1) / (4 + 2))                                       # 3 right of 4 verified, smoothed


def test_end_to_end_on_a_tiny_dataset(tmp_path):
    result = generate(60, 42)
    write_csv(result.rows, tmp_path / "synth.csv")
    write_folds(result.groups, 42, tmp_path / "folds.json")
    art = tmp_path / "artifacts"
    sweep = tmp_path / "sweep" / "L200"
    for d in (art, sweep):
        d.mkdir(parents=True)
        shutil.copy(DEFAULT_WEIGHTS, d / "glasskt_weights.pt")
        shutil.copy(DEFAULT_WEIGHTS.with_name("config.json"), d / "config.json")
    shutil.copy(tmp_path / "synth.csv", sweep / "synth_15c.csv")
    shutil.copy(tmp_path / "folds.json", sweep / "folds.json")
    conclusion = tmp_path / "conclusion.txt"
    conclusion.write_text("(a) a (b) b (c) c (d) d\n")
    out = tmp_path / "recency_diag.md"

    rd.main(["--data", str(tmp_path / "synth.csv"), "--folds", str(tmp_path / "folds.json"), "--config", str(art / "config.json"),
             "--sweep-dir", str(tmp_path / "sweep"), "--recency-dir", str(tmp_path / "recency"), "--forget-dir", str(tmp_path / "forget"),
             "--results", str(tmp_path / "none"), "--n", "40", "--epochs", "2", "--conclusion", str(conclusion), "--out", str(out)])

    text = out.read_text()
    for part in ("## 1. Recency heuristic", "## 2. Fair student-mean baseline", "## 3. Forgetting ablation", "## 4. Recency-aware mastery head",
                 "recency heuristic", "forgetting off", "GlassKT + recency head", "fair student mean", "(a) a (b) b"):
        assert part in text, part
    cfg = json.loads((tmp_path / "recency" / "L50" / "config.json").read_text())
    assert cfg["model"]["recency"] is True and cfg["train"]["max_len"] == 50
    assert json.loads((tmp_path / "recency" / "L200" / "config.json").read_text())["train"]["max_len"] == 200
    forget_csv = pd.read_csv(tmp_path / "forget" / "L200" / "synth_15c.csv")
    assert (forget_csv.groupby("student_id").size() == 200).all()
    assert (tmp_path / "recency" / "cache").exists()

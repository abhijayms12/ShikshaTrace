"""Fast checks for eval/faithfulness.py on hand-made values (no data file, no trained weights)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from glasskt.model import GlassKT
from glasskt.synth import SynthConfig, effective_mastery, p_correct_fn, prereq_index, required_state
from glasskt.qmatrix import load_qmatrix

_SPEC = importlib.util.spec_from_file_location("faithfulness", Path(__file__).resolve().parents[1] / "eval" / "faithfulness.py")
faith = importlib.util.module_from_spec(_SPEC)
sys.modules["faithfulness"] = faith
_SPEC.loader.exec_module(faith)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(42)
    m = GlassKT().eval()
    return m


M = np.array([0.9, 0.2, 0.6, 0.4, 0.8, 0.5, 0.7, 0.3, 0.55, 0.65, 0.35, 0.45, 0.75, 0.85, 0.1])


def test_concept_outside_required_leaves_p_unchanged(model):
    required = [1, 3]
    d = faith.delta_all(model, M, required, 0.3)
    outside = [c for c in range(15) if c not in required]
    assert np.allclose(d[outside], 0.0, atol=1e-7)


def test_setting_a_required_concept_to_one_never_lowers_p(model):
    rng = np.random.default_rng(42)
    for _ in range(50):
        m = rng.uniform(0.0, 1.0, 15)
        required = sorted(rng.choice(15, size=int(rng.integers(1, 4)), replace=False).tolist())
        d = faith.delta_all(model, m, required, float(rng.uniform(-1, 1)))
        assert (d[required] >= -1e-7).all()


def test_true_delta_never_negative_and_zero_outside_prerequisites():
    cfg = SynthConfig()
    index = prereq_index(load_qmatrix())
    rng = np.random.default_rng(42)
    true = rng.uniform(0.1, 0.9, 15)
    t = faith.true_delta_all(true, [4], 0.0, index, cfg)
    assert (t >= -1e-12).all()
    # P_true reuses the synth functions: same value as computing it directly
    base = p_correct_fn(required_state(true, [4], index, cfg.prereq_offset)[0], 0.0, cfg)
    t2 = true.copy()
    t2[4] = 1.0
    assert t[4] == pytest.approx(p_correct_fn(required_state(t2, [4], index, cfg.prereq_offset)[0], 0.0, cfg) - base)
    assert effective_mastery(true, 4, index, cfg.prereq_offset)[0] <= true[4]


def test_bootstrap_ci_contains_the_mean_and_is_deterministic():
    x = np.random.default_rng(1).normal(0.3, 0.2, 200)
    mean, lo, hi = faith.bootstrap_ci(x, n_boot=500)
    assert lo <= mean <= hi
    assert (mean, lo, hi) == faith.bootstrap_ci(x, n_boot=500)


def test_win_tie_loss_sums_to_one():
    w, t, l = faith.win_tie_loss([0.1, 0.0, -0.2, 0.3])
    assert (w, t, l) == (0.5, 0.25, 0.25)


def test_oracle_delta_at_least_delta_cstar_for_any_candidate(model):
    required, cands = [3], [3, 0, 2, 1]
    d = faith.delta_all(model, M, required, 0.0)
    oracle = d[cands].max()
    for cstar in cands:
        assert oracle >= d[cstar]


def test_summarise_item_is_deterministic_and_oracle_dominates(model):
    d = faith.delta_all(model, M, [3, 0], 0.2)
    t = np.linspace(0, 0.3, 15)
    item = {"student_id": 0, "step": 0, "rule": "gated", "n_verified": 7, "asked": 3, "required": [3, 0],
            "candidates": [3, 0, 2, 1], "cstar": 3, "true_bottleneck": 3, "label_reproduced": 1, "d_all": d, "t_all": t}
    a, b = faith.summarise_item(item), faith.summarise_item(item)
    assert a == b or all((a[k] == b[k]) or (a[k] != a[k] and b[k] != b[k]) for k in a)
    assert a["delta_oracle"] >= a["delta_cstar"]
    assert a["cstar_in_R"] == 1 and a["blend_group"] == "n_verified>=5"


@pytest.mark.skipif(not (faith.PKG / "data" / "synth_15c.csv").is_file(), reason="synthetic CSV not generated")
def test_end_to_end_is_deterministic_on_a_few_students(tmp_path):
    first = faith.run(0, n_boot=50, out_dir=tmp_path / "a", max_students=4)
    second = faith.run(0, n_boot=50, out_dir=tmp_path / "b", max_students=4)
    assert len(first) > 0
    assert (tmp_path / "a" / "faithfulness_fold0.csv").read_bytes() == (tmp_path / "b" / "faithfulness_fold0.csv").read_bytes()
    assert (tmp_path / "a" / "faithfulness_fold0.md").read_text() == (tmp_path / "b" / "faithfulness_fold0.md").read_text()
    assert first.label_reproduced.all()

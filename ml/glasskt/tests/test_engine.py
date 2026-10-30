"""GlassKTEngine specifics (the shared contract is in test_contract.py)."""
import json
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest
import torch

from glasskt import GlassKTEngine, load_qmatrix
from glasskt.inference import DEFAULT_WEIGHTS, logit_gradient
from glasskt.model import GlassKT
from glasskt.qmatrix import DEFAULT_QMATRIX_PATH, qmatrix_sha256

QM = load_qmatrix()


def step(c, correct, required=None, difficulty=0.0):
    return {"concept_id": c, "required_concept_ids": [c] if required is None else required,
            "correct": correct, "difficulty": difficulty}


def session(engine, steps):
    history, out = [], None
    for s in steps:
        out = engine.update_and_diagnose(history, s)
        history = out["history"]
    return out


@pytest.fixture(scope="module")
def engine():
    return GlassKTEngine()


def test_loaded_once_cpu_eval_single_thread(monkeypatch):
    loads = []
    real_load = torch.load
    monkeypatch.setattr(torch, "load", lambda *a, **k: loads.append(a) or real_load(*a, **k))
    e = GlassKTEngine()
    assert len(loads) == 1
    session(e, [step(5, 0), step(6, 1), step(8, 0, [8, 7])])
    assert len(loads) == 1                       # nothing is reloaded per call
    assert e.model.training is False
    assert all(not p.requires_grad for p in e.model.parameters())
    assert next(e.model.parameters()).device.type == "cpu"
    assert torch.get_num_threads() == 1


def test_importing_the_package_does_not_load_torch():
    """The backend's mock path (`from glasskt import MockGlassKTEngine`) must not need torch."""
    code = "import sys, glasskt; from glasskt import MockGlassKTEngine; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_default_weights_resolve_to_the_committed_artifact():
    assert DEFAULT_WEIGHTS.is_file() and DEFAULT_WEIGHTS.with_name("config.json").is_file()


def test_mastery_is_fully_model_driven_from_the_fifth_answer(engine):
    out = session(engine, [step(i % 4, i % 2) for i in range(6)])
    assert out["mastery_vector"] == [round(m, 4) for m in engine.model_mastery(out["history"])]


def test_wrong_answer_uses_attribution_and_scores_every_candidate(engine):
    req = [8, 7]
    out = session(engine, [step(5, 0), step(6, 0), step(7, 1), step(8, 0, req)])
    cand = engine.candidates(step(8, 0, req))
    assert out["bottleneck_source"] == "attribution"
    assert sorted(int(k) for k in out["bottleneck_scores"]) == sorted(cand)
    assert all(0.0 <= v <= 1.0 for v in out["bottleneck_scores"].values())
    best = max(out["bottleneck_scores"].values())
    assert out["bottleneck_scores"][str(out["bottleneck_concept_id"])] == best
    # score_c = (1 - m_c) * |g_c| / max|g|, so no score exceeds 1 - m_c
    m = out["mastery_vector"]
    assert all(out["bottleneck_scores"][str(c)] <= round(1 - m[c], 4) + 1e-4 for c in cand)


def test_single_candidate_item_falls_back_to_one_minus_mastery(engine):
    out = session(engine, [step(0, 1), step(0, 0)])      # concept 0 has no prerequisites
    assert out["bottleneck_concept_id"] == 0
    assert out["bottleneck_scores"] == {"0": round(1 - out["mastery_vector"][0], 4)}


def test_empty_required_list_means_the_asked_concept(engine):
    a = engine.update_and_diagnose([], step(3, 0, []))
    b = engine.update_and_diagnose([], step(3, 0, [3]))
    assert a["mastery_vector"] == b["mastery_vector"] and a["bottleneck_scores"] == b["bottleneck_scores"]


def closed_form_logit_gradient(m, q, d, model):
    """d logit / d q' by hand: logit = log(s) - log(1 - s) - beta d, s = -tau log(sum q e^(-m/tau) / sum q)."""
    tau = model.cfg.tau
    e = np.exp(-m / tau)
    num, den = float((q * e).sum()), float(q.sum())
    s = -tau * np.log(num / den)
    ds_dq = -tau * (e / num - 1.0 / den)
    return ds_dq / (s * (1 - s))


def test_logit_gradient_matches_closed_form_and_finite_differences(engine):
    rng = np.random.default_rng(0)
    model = engine.model
    for _ in range(20):
        m = rng.uniform(0.1, 0.9, 15).astype(np.float64)
        q = np.zeros(15)
        q[rng.choice(15, size=rng.integers(1, 4), replace=False)] = 1.0
        d = float(rng.uniform(-1, 1))
        g = logit_gradient(model, torch.tensor(m, dtype=torch.float32), q.astype(np.float32), d)
        np.testing.assert_allclose(g, closed_form_logit_gradient(m, q, d, model), rtol=2e-3, atol=2e-3)

        def logit(qv):
            return float(model.next_logits(None, torch.tensor(m, dtype=torch.float64), torch.tensor(qv, dtype=torch.float64),
                                           torch.tensor(d, dtype=torch.float64)))
        for c in range(15):
            h = 1e-6
            up, down = q.copy(), q.copy()
            up[c] += h
            down[c] -= h
            assert g[c] == pytest.approx((logit(up) - logit(down)) / (2 * h), rel=2e-3, abs=2e-3)


def test_gradient_is_defined_at_zero_entries(engine):
    m = torch.tensor([0.2, 0.7, 0.95] + [0.7] * 12)
    q = np.zeros(15, dtype=np.float32)
    q[1] = 1.0
    g = logit_gradient(engine.model, m, q, 0.0)
    assert np.isfinite(g).all() and g[1] == pytest.approx(0.0, abs=1e-6)   # a lone required concept: scale-free
    assert g[0] < 0 < g[2]         # adding a weaker concept lowers the logit, a stronger one raises it


def test_no_gradient_is_left_on_the_model(engine):
    session(engine, [step(5, 0), step(7, 0, [7, 5])])
    assert all(p.grad is None for p in engine.model.parameters())


def test_free_head_weights_are_rejected(tmp_path):
    shutil.copy(DEFAULT_WEIGHTS, tmp_path / "glasskt_weights.pt")
    cfg = json.loads(DEFAULT_WEIGHTS.with_name("config.json").read_text())
    cfg["model"]["head"] = "free"
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="structured"):
        GlassKTEngine(weights_path=tmp_path / "glasskt_weights.pt")


def test_missing_files_give_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="glasskt_weights.pt"):
        GlassKTEngine(weights_path=tmp_path / "glasskt_weights.pt")


def test_qmatrix_mismatch_is_flagged_not_fatal(tmp_path, engine):
    assert engine.qmatrix_matches_training == (engine.config["qmatrix_sha256"] == qmatrix_sha256())
    path = tmp_path / "q.json"
    path.write_text(DEFAULT_QMATRIX_PATH.read_text(encoding="utf-8") + "\n", encoding="utf-8")  # same graph, different bytes
    other = GlassKTEngine(q_matrix_path=path)
    assert other.qmatrix_matches_training is False
    assert other.update_and_diagnose([], step(1, 1))["bottleneck_source"] != "cold_start"


def test_backend_import_path():
    from ml.glasskt.inference import GlassKTEngine as FromBackend
    assert FromBackend is GlassKTEngine
    assert FromBackend().update_and_diagnose([], step(2, 1))["history"][0]["concept_id"] == 2


def test_latency_smoke(engine):
    """A loose guard (the real number is in eval/benchmark.py): 50-step history, P95 far under 10 ms."""
    rng = np.random.default_rng(1)
    history = [{**step(int(rng.integers(15)), int(rng.integers(2)), difficulty=float(rng.uniform(-1, 1))),
                "steps_since_last": 1} for _ in range(50)]
    times = []
    for i in range(60):
        start = time.perf_counter()
        engine.update_and_diagnose(history, step(i % 15, i % 2))
        times.append((time.perf_counter() - start) * 1000)
    assert float(np.percentile(times[10:], 95)) < 10.0

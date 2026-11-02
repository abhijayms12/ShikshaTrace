"""GlassKTEngine specifics (the shared contract is in test_contract.py)."""
import json
import logging
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest
import torch

import glasskt.inference as inference
from glasskt import GlassKTEngine
from glasskt.inference import ALLOW_MISMATCH_ENV, DEFAULT_WEIGHTS, QMatrixMismatchError, gated_attribution, margin_attribution
from glasskt.model import GlassKT
from glasskt.qmatrix import DEFAULT_QMATRIX_PATH, qmatrix_sha256

CONFIG = DEFAULT_WEIGHTS.with_name("config.json")


def step(c, correct, required=None, difficulty=0.0):
    return {"concept_id": c, "required_concept_ids": [c] if required is None else required,
            "correct": correct, "difficulty": difficulty}


def session(engine, steps):
    history, out = [], None
    for s in steps:
        out = engine.update_and_diagnose(history, s)
        history = out["history"]
    return out


def copy_artifacts(tmp_path, **config_changes):
    """A private copy of the weights and config, with the given top-level config keys replaced."""
    shutil.copy(DEFAULT_WEIGHTS, tmp_path / "glasskt_weights.pt")
    cfg = json.loads(CONFIG.read_text())
    cfg.update(config_changes)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return tmp_path / "glasskt_weights.pt"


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
    assert DEFAULT_WEIGHTS.is_file() and CONFIG.is_file()


def test_committed_weights_match_the_repo_q_matrix(engine):
    assert engine.qmatrix_matches_training
    assert engine.config["qmatrix_sha256"] == qmatrix_sha256(DEFAULT_QMATRIX_PATH)


def test_mastery_is_fully_model_driven_from_the_fifth_answer(engine):
    out = session(engine, [step(i % 4, i % 2) for i in range(6)])
    assert out["mastery_vector"] == [round(m, 4) for m in engine.model_mastery(out["history"])]


# ---- margin attribution ------------------------------------------------------------------------
def test_margin_rule_cases():
    m = [0.5] * 15
    m[5], m[6], m[7], m[8] = 0.30, 0.20, 0.45, 0.60
    cands = [8, 7, 5, 6]                                   # the asked concept first, then the others
    assert margin_attribution(m, 8, cands, 0.0)[0] == 6    # weakest prerequisite, 0.20 < 0.60
    assert margin_attribution(m, 8, cands, 0.39)[0] == 6   # gap 0.40 is still above delta
    assert margin_attribution(m, 8, cands, 0.40)[0] == 8   # gap equal to delta: not strictly weaker
    assert margin_attribution(m, 8, cands, 0.5)[0] == 8
    m[8] = 0.10
    assert margin_attribution(m, 8, cands, 0.0)[0] == 8    # the asked concept is the weakest
    m[8] = 0.20
    assert margin_attribution(m, 8, cands, 0.0)[0] == 8    # a tie goes to the asked concept
    assert margin_attribution(m, 8, [8], 0.0) == (8, {8: 0.0})   # no prerequisites to blame
    best, scores = margin_attribution([0.4, 0.9] + [0.5] * 13, 1, [1, 0], 0.05)
    assert best == 0 and scores == {1: 0.0, 0: pytest.approx(0.5)}  # score = m_asked - m_c


def test_gated_rule_cases():
    m = [0.5] * 15
    m[5], m[6], m[7], m[8] = 0.30, 0.20, 0.45, 0.60
    cands = [8, 7, 5, 6]
    ev = [0] * 15
    ev[5], ev[6], ev[7], ev[8] = 3, 1, 2, 4
    gate = lambda delta, k, enabled=True: gated_attribution(m, 8, cands, ev, delta, k, enabled)[0]  # noqa: E731
    assert gate(0.0, 0) == 6                     # no gate: the weakest prerequisite, like the margin rule
    assert gate(0.0, 2) == 5                     # 6 has only 1 attempt, so the next weakest with enough evidence
    assert gate(0.0, 4) == 8                     # nothing has 4 attempts: the asked concept
    assert gate(0.25, 2) == 5                    # 5 is 0.30 below the asked concept, above delta 0.25
    assert gate(0.30, 2) == 8                    # equal to delta: not strictly weaker
    assert gate(0.0, 0, enabled=False) == 8      # switched off: always the asked concept
    assert gated_attribution(m, 8, cands, ev, 0.0, 0)[0] == margin_attribution(m, 8, cands, 0.0)[0]
    assert gated_attribution(m, 8, cands, ev, 0.0, 2)[1] == {8: 0.0, 7: pytest.approx(0.15), 5: pytest.approx(0.30), 6: pytest.approx(0.40)}
    ev[5] = 0
    assert gate(0.0, 2) == 7                     # 5 lost its evidence; 7 is weaker than the asked 0.60 and has 2 attempts


def test_wrong_answer_uses_the_gated_rule(engine):
    req = [8, 7]
    out = session(engine, [step(5, 0), step(6, 0), step(7, 1), step(8, 0, req)])
    m = out["mastery_vector"]
    cand = engine.candidates(step(8, 0, req))
    assert out["bottleneck_source"] == "attribution"
    assert sorted(int(k) for k in out["bottleneck_scores"]) == sorted(cand)        # every candidate is scored
    assert out["bottleneck_scores"] == {str(c): round(m[8] - m[c], 4) for c in cand}
    assert out["bottleneck_scores"]["8"] == 0.0
    expected = gated_attribution(m, 8, cand, out["concept_evidence"], engine.delta, engine.min_attempts, engine.prereq_blame_enabled)[0]
    assert out["bottleneck_concept_id"] == expected


def test_prerequisite_needs_evidence_before_it_is_blamed(tmp_path):
    """With the gate on, a weak prerequisite the student never attempted is not blamed; with it off it is."""
    history_steps = [step(8, 0, [8]), step(8, 0, [8]), step(8, 1, [8])]               # never touches 5, 6 or 7
    strict = GlassKTEngine(weights_path=copy_artifacts(tmp_path, attribution={"prereq_blame_enabled": True, "delta": 0.0, "min_attempts": 1}))
    loose = GlassKTEngine(weights_path=copy_artifacts(tmp_path, attribution={"prereq_blame_enabled": True, "delta": 0.0, "min_attempts": 0}))
    a = session(strict, history_steps + [step(8, 0, [8])])
    b = session(loose, history_steps + [step(8, 0, [8])])
    assert a["concept_evidence"][5] == a["concept_evidence"][6] == a["concept_evidence"][7] == 0
    assert a["bottleneck_concept_id"] == 8                                             # no evidence on any prerequisite
    assert a["mastery_vector"] == b["mastery_vector"]                                  # only the attribution differs


def test_single_candidate_item_blames_the_asked_concept(engine):
    out = session(engine, [step(0, 1), step(0, 0)])      # concept 0 has no prerequisites
    assert out["bottleneck_concept_id"] == 0 and out["bottleneck_scores"] == {"0": 0.0}


def test_empty_required_list_means_the_asked_concept(engine):
    a = engine.update_and_diagnose([], step(3, 0, []))
    b = engine.update_and_diagnose([], step(3, 0, [3]))
    assert a["mastery_vector"] == b["mastery_vector"] and a["bottleneck_scores"] == b["bottleneck_scores"]


def test_attribution_settings_come_from_config_with_defaults(tmp_path, engine):
    saved = json.loads(CONFIG.read_text())["attribution"]
    assert (engine.prereq_blame_enabled, engine.delta, engine.min_attempts) == (saved["prereq_blame_enabled"], saved["delta"], saved["min_attempts"])
    custom = GlassKTEngine(weights_path=copy_artifacts(tmp_path, attribution={"prereq_blame_enabled": False, "delta": 0.25, "min_attempts": 3}))
    assert (custom.prereq_blame_enabled, custom.delta, custom.min_attempts) == (False, 0.25, 3)
    other = tmp_path / "no_attribution"
    other.mkdir()
    path = copy_artifacts(other)
    cfg = json.loads((other / "config.json").read_text())
    cfg.pop("attribution", None)
    (other / "config.json").write_text(json.dumps(cfg))
    bare = GlassKTEngine(weights_path=path)                  # no block at all: enabled, delta 0, min_attempts 2
    assert (bare.prereq_blame_enabled, bare.delta, bare.min_attempts) == (True, 0.0, 2)
    steps = [step(5, 0), step(6, 0), step(7, 1), step(8, 0, [8, 7])]
    off = GlassKTEngine(weights_path=copy_artifacts(tmp_path, attribution={"prereq_blame_enabled": False, "delta": 0.0, "min_attempts": 0}))
    assert session(off, steps)["bottleneck_concept_id"] == 8                 # switched off: always the asked concept
    huge = GlassKTEngine(weights_path=copy_artifacts(tmp_path, attribution={"prereq_blame_enabled": True, "delta": 5.0, "min_attempts": 0}))
    assert session(huge, steps)["bottleneck_concept_id"] == 8                # no prerequisite can be 5 weaker


def test_the_gradient_code_path_is_gone():
    assert not hasattr(inference, "logit_gradient")


def test_margin_rule_is_the_closed_form_of_the_softmin_gradient():
    """CLAUDE.md derivation, checked with autograd on the model's own softmin head. For q' with required
    set R and a concept c outside it, d logit / d q_c has the sign of (m_c - s) and the same ordering as
    m_c (monotone in the mastery gap), where s is the softmin of R; for a lone required concept it is 0
    at that concept's own entry."""
    model = GlassKT().eval()
    rng = np.random.default_rng(0)
    for _ in range(30):
        m = torch.tensor(rng.uniform(0.05, 0.95, 15), dtype=torch.float64)
        required = rng.choice(15, size=int(rng.integers(1, 4)), replace=False)
        q = torch.zeros(15, dtype=torch.float64)
        q[required] = 1.0
        q.requires_grad_(True)
        logit = model.next_logits(None, m, q, torch.tensor(0.3, dtype=torch.float64))
        logit.backward()
        g = q.grad.numpy()
        s = float(model.softmin(m, q.detach()))
        outside = [c for c in range(15) if c not in required]
        order_by_grad = sorted(outside, key=lambda c: g[c])
        order_by_mastery = sorted(outside, key=lambda c: float(m[c]))
        assert order_by_grad == order_by_mastery
        for c in outside:
            assert np.sign(g[c]) == np.sign(float(m[c]) - s) or abs(g[c]) < 1e-9
        if len(required) == 1:
            assert g[required[0]] == pytest.approx(0.0, abs=1e-9)
            # a lone required concept: s == its mastery, so only prerequisites weaker than it get a negative gradient
            assert s == pytest.approx(float(m[required[0]]), abs=1e-6)


# ---- loading ----------------------------------------------------------------------------------
def test_free_head_weights_are_rejected(tmp_path):
    cfg = json.loads(CONFIG.read_text())
    cfg["model"]["head"] = "free"
    path = copy_artifacts(tmp_path, model=cfg["model"])
    with pytest.raises(ValueError, match="structured"):
        GlassKTEngine(weights_path=path)


def test_missing_files_give_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="glasskt_weights.pt"):
        GlassKTEngine(weights_path=tmp_path / "glasskt_weights.pt")


def test_qmatrix_hash_mismatch_is_an_error_unless_allowed(tmp_path, monkeypatch, caplog):
    other = tmp_path / "q.json"
    other.write_text(DEFAULT_QMATRIX_PATH.read_text(encoding="utf-8") + "\n", encoding="utf-8")  # same graph, other bytes
    monkeypatch.delenv(ALLOW_MISMATCH_ENV, raising=False)
    with pytest.raises(QMatrixMismatchError, match=ALLOW_MISMATCH_ENV):
        GlassKTEngine(q_matrix_path=other)
    monkeypatch.setenv(ALLOW_MISMATCH_ENV, "0")
    with pytest.raises(QMatrixMismatchError):
        GlassKTEngine(q_matrix_path=other)             # only "1" opts in

    monkeypatch.setenv(ALLOW_MISMATCH_ENV, "1")
    with caplog.at_level(logging.WARNING, logger="glasskt.inference"):
        allowed = GlassKTEngine(q_matrix_path=other)
    assert allowed.qmatrix_matches_training is False
    assert any("differs" in r.message for r in caplog.records)
    assert allowed.update_and_diagnose([], step(1, 1))["bottleneck_source"] != "cold_start"


def test_env_q_matrix_is_hashed_too(tmp_path, monkeypatch):
    other = tmp_path / "q.json"
    other.write_text(DEFAULT_QMATRIX_PATH.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    monkeypatch.delenv(ALLOW_MISMATCH_ENV, raising=False)
    monkeypatch.setenv("SHIKSHA_QMATRIX", str(other))
    with pytest.raises(QMatrixMismatchError):
        GlassKTEngine()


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

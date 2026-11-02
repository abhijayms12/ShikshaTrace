"""The recency-aware mastery head (a model flag, default off) and the no-forgetting synth flag."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from glasskt import GlassKTEngine
from glasskt.inference import DEFAULT_WEIGHTS
from glasskt.model import RECENCY_CAP, GlassKT, History, steps_bucket
from glasskt.synth import SynthConfig, generate, main as synth_main
from glasskt.train import run_fold


def make_history(rows, correct=None):
    """History for one sequence: rows is a list of required-concept lists."""
    T = len(rows)
    q = torch.zeros(1, T, 15)
    for t, req in enumerate(rows):
        q[0, t, req] = 1.0
    return History(q, torch.zeros(1, T), torch.zeros(1, T, dtype=torch.long) if correct is None else torch.tensor([correct]),
                   torch.zeros(1, T, dtype=torch.long))


def python_gaps(rows, cap=RECENCY_CAP):
    out, last = [], {}
    for t, req in enumerate(rows):
        for c in req:
            last[c] = t
        out.append([min(t - last[c], cap) if c in last else cap for c in range(15)])
    return out


def test_recency_gaps_match_a_plain_loop():
    rng = np.random.default_rng(0)
    rows = [list(rng.choice(15, size=int(rng.integers(1, 3)), replace=False)) for _ in range(40)]
    model = GlassKT(recency=True)
    gaps = model.recency_gaps(make_history(rows).q)[0].long().tolist()
    assert gaps == python_gaps(rows)
    assert gaps[0][rows[0][0]] == 0                                 # practised at this very step
    never = [c for c in range(15) if all(c not in r for r in rows)]
    assert all(gaps[-1][c] == RECENCY_CAP for c in never) or not never


def test_recency_gaps_cap_and_padding():
    model = GlassKT(recency=True)
    long_rows = [[0]] + [[1]] * 600                                 # concept 0 last practised 600 steps ago: capped at 500
    assert model.recency_gaps(make_history(long_rows).q)[0, -1, 0].item() == RECENCY_CAP
    q = make_history([[2], [3]]).q
    padded = torch.cat([q, torch.zeros(1, 3, 15)], dim=1)           # right padding is not practice
    assert torch.equal(model.recency_gaps(padded)[:, :2], model.recency_gaps(q))


def test_default_is_off_and_unchanged():
    off = GlassKT().eval()
    assert off.config()["recency"] is False and not hasattr(off, "rec_a")
    assert "rec_a" not in off.state_dict()
    h = make_history([[1], [2], [1]])
    hid = off.encode(h)
    assert torch.equal(off.mastery(h), torch.sigmoid(off.mastery_head(hid)))            # exactly the plain head
    assert torch.equal(off.mastery_last(h), torch.sigmoid(off.mastery_head(hid[:, -1])))


def test_recency_head_starts_as_the_plain_head_and_learns():
    torch.manual_seed(0)
    plain = GlassKT().eval()
    on = GlassKT(recency=True).eval()
    on.load_state_dict(plain.state_dict(), strict=False)
    assert on.rec_a.abs().sum() == 0 and on.rec_b.abs().sum() == 0
    h = make_history([[1], [2], [1], [5]])
    assert torch.allclose(on.mastery(h), plain.mastery(h), atol=1e-6)                  # zeros: same as the plain head

    on.train()
    loss = on.step_logits(h, h.q.roll(-1, 1), h.d).sum()    # the next item's concepts have gaps above 0
    loss.backward()
    assert on.rec_a.grad is not None and on.rec_b.grad is not None
    assert on.rec_b.grad.abs().sum() > 0                                                # b always gets a gradient
    assert on.rec_a.grad.abs().sum() > 0                                                # a does once a gap is non-zero


def test_gap_effect_is_exactly_a_log1p_gap_plus_b():
    torch.manual_seed(1)
    model = GlassKT(recency=True).eval()
    with torch.no_grad():
        model.rec_a.copy_(torch.linspace(-0.3, 0.3, 15))
        model.rec_b.copy_(torch.linspace(0.2, -0.2, 15))
    rows = [[1], [2], [3], [1], [4], [2]]
    h = make_history(rows)
    with torch.no_grad():
        hid = model.encode(h)
        base = model.mastery_head(hid)
        m = model.mastery(h)
    gap = torch.tensor(python_gaps(rows), dtype=torch.float32)[None]
    expected = torch.sigmoid(base + model.rec_a * torch.log1p(gap) + model.rec_b)
    assert torch.allclose(m, expected, atol=1e-6)


def test_mastery_last_picks_the_last_valid_position():
    torch.manual_seed(2)
    for recency in (False, True):
        model = GlassKT(recency=recency).eval()
        if recency:
            with torch.no_grad():
                model.rec_a.fill_(-0.1)
        rows = [[1], [2], [3], [4], [5]]
        h = make_history(rows)
        padded = History(torch.cat([h.q, torch.zeros(1, 2, 15)], 1), torch.zeros(1, 7), torch.zeros(1, 7, dtype=torch.long),
                         torch.zeros(1, 7, dtype=torch.long), torch.tensor([5]))
        assert torch.allclose(model.mastery_last(padded), model.mastery(h)[:, -1], atol=1e-5)


def test_default_engine_mastery_is_the_plain_head_exactly():
    engine = GlassKTEngine()
    history = []
    for i in range(12):
        history = engine.update_and_diagnose(history, {"concept_id": i % 5, "required_concept_ids": [i % 5], "correct": i % 2})["history"]
    with torch.no_grad():
        t = engine._tensors(history)
        plain = torch.sigmoid(engine.model.mastery_head(engine.model.encode(t)[:, -1]))[0]
    assert engine.model_mastery(history) == [float(x) for x in plain]


def recency_engine(tmp_path, a, b):
    torch.manual_seed(3)
    model = GlassKT(recency=True)
    with torch.no_grad():
        model.rec_a.copy_(a)
        model.rec_b.copy_(b)
    cfg = json.loads(DEFAULT_WEIGHTS.with_name("config.json").read_text())
    cfg["model"] = model.config()
    torch.save(model.state_dict(), tmp_path / "glasskt_weights.pt")
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return GlassKTEngine(weights_path=tmp_path / "glasskt_weights.pt")


def test_engine_computes_gaps_from_the_history(tmp_path):
    d0, d1 = tmp_path / "zero", tmp_path / "on"
    d0.mkdir(), d1.mkdir()
    a = torch.linspace(-0.4, 0.4, 15)
    plain_like, on = recency_engine(d0, torch.zeros(15), torch.zeros(15)), recency_engine(d1, a, torch.zeros(15))
    # the two engines share weights (same seed), so the mastery logits differ by exactly a_c * log1p(gap_c)
    history, steps = [], [3, 4, 5, 3, 6, 7, 8, 4, 9, 9]
    for i, c in enumerate(steps):
        history = on.update_and_diagnose(history, {"concept_id": c, "required_concept_ids": [c], "correct": i % 2})["history"]
    gaps = python_gaps([[h["concept_id"]] for h in history])[-1]
    m_on, m_zero = on.model_mastery(history), plain_like.model_mastery(history)
    for c in range(15):
        logit = lambda p: float(np.log(p / (1 - p)))  # noqa: E731
        assert logit(m_on[c]) - logit(m_zero[c]) == pytest.approx(float(a[c]) * np.log1p(gaps[c]), abs=1e-4)
    assert gaps[3] == 6 and gaps[0] == RECENCY_CAP                 # concept 3 last practised 6 steps ago, 0 never
    # the output contract is unchanged
    out = on.update_and_diagnose(history, {"concept_id": 3, "required_concept_ids": [3], "correct": 0})
    assert len(out["mastery_vector"]) == 15 and out["bottleneck_source"] == "attribution"


def test_training_the_recency_head_runs_and_is_loadable(tmp_path):
    result = generate(60, 42)
    from glasskt.synth import write_csv, write_folds
    write_csv(result.rows, tmp_path / "synth.csv")
    write_folds(result.groups, 42, tmp_path / "folds.json")
    out = run_fold(tmp_path / "synth.csv", tmp_path / "folds.json", 0, out=tmp_path / "w" / "glasskt_weights.pt",
                   results_dir=tmp_path / "res", max_epochs=2, recency=True, log=lambda *a: None)
    cfg = json.loads((tmp_path / "w" / "config.json").read_text())
    assert cfg["model"]["recency"] is True and out["metrics"]["auc"] > 0.4
    state = torch.load(tmp_path / "w" / "glasskt_weights.pt")
    assert "rec_a" in state and "rec_b" in state
    engine = GlassKTEngine(weights_path=tmp_path / "w" / "glasskt_weights.pt")
    assert engine.model.cfg.recency is True


def test_no_forgetting_flag(tmp_path):
    synth_main(["--n", "20", "--length", "60", "--no-forgetting", "--out-dir", str(tmp_path / "off")])
    synth_main(["--n", "20", "--length", "60", "--out-dir", str(tmp_path / "on")])

    def decreases(path):
        df = pd.read_csv(path)
        n = 0
        for _, rows in df.groupby("student_id"):
            prev = None
            for r in rows.itertuples():
                cur = np.array(json.loads(r.true_mastery))
                if prev is not None:
                    n += int((cur < prev - 1e-5).sum())
                prev = cur
        return n

    assert decreases(tmp_path / "off" / "synth_15c.csv") == 0           # nothing is ever forgotten
    assert decreases(tmp_path / "on" / "synth_15c.csv") > 100           # the default forgets every unpractised concept
    assert SynthConfig().forget == 0.995                                # the default is unchanged

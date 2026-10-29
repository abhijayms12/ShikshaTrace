import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from glasskt.model import DecayAttention, GlassKT, History, load_model, save_weights, steps_bucket

C = 6
TINY = dict(num_concepts=C, hidden=16, heads=2, layers=2, dropout=0.2)


def make_history(B=3, T=7, seed=0, lengths=None):
    g = torch.Generator().manual_seed(seed)
    q = (torch.rand(B, T, C, generator=g) < 0.4).float()
    q[..., 0] = torch.where(q.sum(-1) == 0, torch.ones(B, T), q[..., 0])  # at least one required concept
    return History(
        q=q, d=torch.rand(B, T, generator=g) * 2 - 1, correct=torch.randint(0, 2, (B, T), generator=g),
        bucket=torch.randint(0, 8, (B, T), generator=g), lengths=lengths,
    )


def one_hot_next(B, idx=(0,)):
    q = torch.zeros(B, C)
    q[:, list(idx)] = 1.0
    return q


@pytest.fixture
def model():
    torch.manual_seed(0)
    return GlassKT(**TINY).eval()


def test_output_shapes(model):
    h = make_history(B=3, T=7)
    assert model.mastery(h).shape == (3, 7, C)
    q_next, d_next = torch.rand(3, 7, C), torch.rand(3, 7)
    assert model.step_logits(h, q_next, d_next).shape == (3, 7)
    assert model.predict(h, one_hot_next(3, (1, 2)), torch.zeros(3)).shape == (3,)
    assert model.encode(h).shape == (3, 7, 16)


def test_mastery_is_strictly_between_0_and_1(model):
    m = model.mastery(make_history())
    assert torch.all(m > 0) and torch.all(m < 1)
    p = model.predict(make_history(), one_hot_next(3), torch.zeros(3))
    assert torch.all(p > 0) and torch.all(p < 1)


def test_causal_mask_future_steps_do_not_change_past_outputs(model):
    h = make_history(B=2, T=9)
    k = 5
    other = make_history(B=2, T=9, seed=99)
    future_changed = History(
        q=torch.cat([h.q[:, :k], other.q[:, k:]], 1), d=torch.cat([h.d[:, :k], other.d[:, k:]], 1),
        correct=torch.cat([h.correct[:, :k], 1 - h.correct[:, k:]], 1),
        bucket=torch.cat([h.bucket[:, :k], other.bucket[:, k:]], 1),
    )
    assert not torch.equal(h.q[:, k:], future_changed.q[:, k:])
    assert torch.allclose(model.mastery(h)[:, :k], model.mastery(future_changed)[:, :k], atol=1e-6)
    q_next, d_next = torch.rand(2, 9, C), torch.rand(2, 9)
    assert torch.allclose(model.step_logits(h, q_next, d_next)[:, :k], model.step_logits(future_changed, q_next, d_next)[:, :k], atol=1e-5)
    # and the future does change when the future changes
    assert not torch.allclose(model.mastery(h)[:, k:], model.mastery(future_changed)[:, k:], atol=1e-4)


def test_decay_bias_is_applied_before_softmax():
    """With zero q/k the logits are 0, so the weights are exactly softmax(-softplus(theta) * distance):
    each row sums to 1 over the causal keys. Applying the decay after the softmax would not renormalise."""
    attn = DecayAttention(hidden=8, heads=2, dropout=0.0, theta_init=0.5).eval()
    with torch.no_grad():
        attn.qkv.weight.zero_()
        attn.qkv.bias.zero_()
        attn.theta.copy_(torch.tensor([math.log(math.expm1(0.5)), math.log(math.expm1(2.0))]))
    x = torch.randn(1, 5, 8)
    _, w = attn(x, return_weights=True)                          # (1, heads, T, T)
    for head, rate in enumerate((0.5, 2.0)):
        for i in range(5):
            raw = torch.tensor([math.exp(-rate * (i - j)) for j in range(i + 1)])
            expected = raw / raw.sum()
            assert torch.allclose(w[0, head, i, : i + 1], expected, atol=1e-6)
            assert w[0, head, i, i + 1:].abs().sum() == 0        # causal
    assert torch.allclose(w.sum(-1), torch.ones(1, 2, 5), atol=1e-6)
    # a larger decay puts more weight on the most recent step
    assert w[0, 1, 4, 4] > w[0, 0, 4, 4]


def test_decay_init_matches_theta_init():
    for theta_init in (0.1, 0.5, 1.0):
        attn = DecayAttention(hidden=8, heads=4, dropout=0.0, theta_init=theta_init)
        assert torch.allclose(attn.decay(), torch.full((4,), theta_init), atol=1e-6)
    assert torch.allclose(GlassKT(**TINY).decay_rates(), torch.full((2, 2), 0.1), atol=1e-6)


def test_gradient_wrt_q_next_is_finite_and_nonzero_at_zero_entries(model):
    h = make_history(B=2, T=5)
    q_next = one_hot_next(2, (1, 3)).requires_grad_(True)
    model.predict(h, q_next, torch.tensor([0.3, -0.5])).sum().backward()
    grad = q_next.grad
    assert torch.isfinite(grad).all()
    zero_entries = (q_next.detach() == 0)
    assert zero_entries.any()
    assert (grad[zero_entries].abs() > 1e-9).all()


def test_softmin_formula(model):
    m = torch.tensor([[0.2, 0.5, 0.9, 0.4, 0.6, 0.8]])
    tau = model.cfg.tau
    # a single concept: the softmin is that concept's mastery
    assert torch.allclose(model.softmin(m, one_hot_next(1, (2,))), m[:, 2], atol=1e-5)
    # several concepts: between the minimum and the mean, and equal to the definition
    q = one_hot_next(1, (0, 2, 4))
    s = model.softmin(m, q)
    expected = -tau * torch.log(sum(torch.exp(-m[:, c] / tau) for c in (0, 2, 4)) / 3)
    assert torch.allclose(s, expected, atol=1e-5)
    assert m[:, [0, 2, 4]].min() <= s <= m[:, [0, 2, 4]].mean()


def test_structured_prediction_matches_the_definition(model):
    h = make_history(B=2, T=6)
    q_next, d_next = one_hot_next(2, (1, 4)), torch.tensor([0.5, -0.5])
    s = model.softmin(model.mastery(h)[:, -1], q_next).clamp(1e-4, 1 - 1e-4)
    expected = torch.sigmoid(torch.log(s / (1 - s)) - model.beta * d_next)
    assert torch.allclose(model.predict(h, q_next, d_next), expected, atol=1e-5)
    # a harder item is less likely to be answered correctly
    assert torch.all(model.predict(h, q_next, torch.ones(2)) < model.predict(h, q_next, -torch.ones(2)))


def test_predict_uses_the_last_valid_step_of_a_padded_batch(model):
    h = make_history(B=2, T=8)
    lengths = torch.tensor([5, 8])
    padded = h._replace(lengths=lengths)
    q_next, d_next = one_hot_next(2, (1,)), torch.zeros(2)
    got = model.predict(padded, q_next, d_next)
    short = History(h.q[:1, :5], h.d[:1, :5], h.correct[:1, :5], h.bucket[:1, :5])
    assert torch.allclose(got[0], model.predict(short, q_next[:1], d_next[:1])[0], atol=1e-5)
    assert torch.allclose(got[1], model.predict(h, q_next, d_next)[1], atol=1e-5)


def test_free_head_ablation(model):
    free = GlassKT(**TINY, head="free").eval()
    h = make_history()
    assert free.free_head.in_features == 32  # hidden + e_q'
    assert free.predict(h, one_hot_next(3, (1, 2)), torch.zeros(3)).shape == (3,)
    assert free.mastery(h).shape == (3, 7, C)
    assert model.free_head is None
    with pytest.raises(ValueError):
        GlassKT(**TINY, head="nope")


def test_question_embedding_is_the_rasch_form(model):
    q = one_hot_next(1, (1, 3))
    d = torch.tensor([0.5])
    expected = (model.E[1] + model.E[3]) / 2 + 0.5 * (model.D[1] + model.D[3]) / 2
    assert torch.allclose(model.question_embedding(q, d)[0], expected, atol=1e-6)


def test_steps_bucket_is_log_scaled_and_capped():
    gaps = np.array([0, 1, 2, 3, 6, 7, 14, 15, 30, 31, 62, 63, 126, 127, 5000])
    assert steps_bucket(gaps).tolist() == [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7]
    assert steps_bucket(torch.tensor(gaps)).tolist() == steps_bucket(gaps).tolist()
    assert steps_bucket(gaps).max() == 7


def test_save_load_round_trip_gives_identical_outputs(tmp_path):
    torch.manual_seed(3)
    for head in ("structured", "free"):
        model = GlassKT(**TINY, head=head).eval()
        h = make_history()
        q_next, d_next = one_hot_next(3, (1, 2)), torch.tensor([0.1, 0.2, -0.3])
        save_weights(model, tmp_path / f"{head}.pt")
        loaded = load_model(tmp_path / f"{head}.pt", model.config())
        assert torch.equal(model.mastery(h), loaded.mastery(h))
        assert torch.equal(model.predict(h, q_next, d_next), loaded.predict(h, q_next, d_next))
        assert torch.equal(model.decay_rates(), loaded.decay_rates()) and torch.equal(model.beta, loaded.beta)

"""GlassKT: a knowledge-tracing transformer with a structured, interpretable prediction head.

Per verified step the model sees the required concepts (multi-hot q), the logged difficulty d,
the response (0/1) and a log-bucketed `steps_since_last`. A causal transformer encodes the
sequence; a mastery head turns each hidden state into a per-concept mastery m_t in (0, 1), the
state after step t. The next item is predicted from m_t alone, through a weighted softmin over
the item's required concepts, so a wrong answer can be attributed to a concept by gradients.

Sequences are right-padded. Rows with correct == -1 are never part of a sequence (see train.py).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

NUM_BUCKETS = 8
HEADS = ("structured", "free")
RECENCY_CAP = 500  # steps; also the gap of a concept that was never practised


def steps_bucket(gap):
    """Log bucket of steps_since_last: floor(log2(1 + gap)) capped at 7, so 0 | 1-2 | 3-6 | 7-14 | ...

    Integer thresholds (gap + 1 >= 2**k) keep it exact at the bucket edges. Works on numpy
    arrays and torch tensors of ints.
    """
    return sum((gap + 1 >= 2**k).astype(int) if hasattr(gap, "astype") else (gap + 1 >= 2**k).long()
               for k in range(1, NUM_BUCKETS))


class History(NamedTuple):
    """A batch of verified steps, oldest first, right-padded. Shapes are (B, T[, C])."""
    q: torch.Tensor                 # float multi-hot of the required concepts
    d: torch.Tensor                 # float difficulty as logged (0 = unknown)
    correct: torch.Tensor           # long 0/1
    bucket: torch.Tensor            # long in [0, 8)
    lengths: torch.Tensor | None = None  # long (B,), valid steps per row; default all T


def _inv_softplus(x: float) -> float:
    return math.log(math.expm1(x))


class DecayAttention(nn.Module):
    """Causal multi-head self-attention with a learned per-head decay on the logits.

    logits[h, i, j] = q_i . k_j / sqrt(d_head) - softplus(theta_h) * (i - j) for j <= i, and the
    decay is added BEFORE the softmax, so each row still sums to 1.
    """

    def __init__(self, hidden: int, heads: int, dropout: float, theta_init: float):
        super().__init__()
        if hidden % heads:
            raise ValueError("hidden must be divisible by heads")
        self.heads, self.d_head = heads, hidden // heads
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.out = nn.Linear(hidden, hidden)
        self.theta = nn.Parameter(torch.full((heads,), _inv_softplus(theta_init)))
        self.drop = nn.Dropout(dropout)

    def decay(self) -> torch.Tensor:
        return F.softplus(self.theta)

    def forward(self, x: torch.Tensor, return_weights: bool = False):
        B, T, H = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.heads, self.d_head).permute(2, 0, 3, 1, 4)
        logits = q @ k.transpose(-1, -2) / math.sqrt(self.d_head)               # (B, heads, T, T)
        pos = torch.arange(T, device=x.device)
        distance = (pos[:, None] - pos[None, :]).clamp(min=0).to(x.dtype)       # i - j
        logits = logits - self.decay()[None, :, None, None] * distance          # decay, before softmax
        logits = logits.masked_fill(pos[None, :] > pos[:, None], float("-inf"))  # causal
        weights = torch.softmax(logits, dim=-1)
        ctx = (self.drop(weights) @ v).transpose(1, 2).reshape(B, T, H)
        out = self.out(ctx)
        return (out, weights) if return_weights else out


class Block(nn.Module):
    """Pre-norm transformer block with residual connections."""

    def __init__(self, hidden: int, heads: int, dropout: float, theta_init: float):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(hidden), nn.LayerNorm(hidden)
        self.attn = DecayAttention(hidden, heads, dropout, theta_init)
        self.ffn = nn.Sequential(nn.Linear(hidden, 4 * hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * hidden, hidden))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(self.norm1(x)))
        return x + self.drop(self.ffn(self.norm2(x)))


@dataclass
class ModelConfig:
    num_concepts: int = 15
    hidden: int = 64
    heads: int = 4
    layers: int = 2
    dropout: float = 0.2
    theta_init: float = 0.1
    tau: float = 0.1
    beta_init: float = 1.0
    head: str = "structured"  # "free" is the ablation: Linear(hidden + e_q' -> 1)
    recency: bool = False     # recency-aware mastery head: m_c = sigmoid(W h + a_c log1p(gap_c) + b_c)


class GlassKT(nn.Module):
    def __init__(self, num_concepts: int = 15, hidden: int = 64, heads: int = 4, layers: int = 2, dropout: float = 0.2,
                 theta_init: float = 0.1, tau: float = 0.1, beta_init: float = 1.0, head: str = "structured",
                 recency: bool = False):
        super().__init__()
        if head not in HEADS:
            raise ValueError(f"head must be one of {HEADS}")
        self.cfg = ModelConfig(num_concepts, hidden, heads, layers, dropout, theta_init, tau, beta_init, head, recency)
        self.E = nn.Parameter(torch.randn(num_concepts, hidden) * 0.1)   # concept embedding
        self.D = nn.Parameter(torch.randn(num_concepts, hidden) * 0.1)   # concept difficulty direction
        self.response = nn.Embedding(2, hidden)
        self.bucket = nn.Embedding(NUM_BUCKETS, hidden)
        for emb in (self.response, self.bucket):
            nn.init.normal_(emb.weight, std=0.1)
        self.blocks = nn.ModuleList(Block(hidden, heads, dropout, theta_init) for _ in range(layers))
        self.norm = nn.LayerNorm(hidden)
        self.mastery_head = nn.Linear(hidden, num_concepts)
        if recency:  # per concept; zeros, so training starts from the plain head
            self.rec_a = nn.Parameter(torch.zeros(num_concepts))
            self.rec_b = nn.Parameter(torch.zeros(num_concepts))
        self.beta = nn.Parameter(torch.tensor(float(beta_init)))
        self.free_head = nn.Linear(2 * hidden, 1) if head == "free" else None

    # ---- embeddings and encoder ----------------------------------------------------------------
    def question_embedding(self, q: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        """Rasch style: e_q = (q @ E) / sum(q) + d * (q @ D) / sum(q)."""
        n = q.sum(-1, keepdim=True).clamp_min(1.0)
        return (q @ self.E) / n + d.unsqueeze(-1) * (q @ self.D) / n

    def encode(self, history: History) -> torch.Tensor:
        x = (self.question_embedding(history.q, history.d)
             + self.response(history.correct) + self.bucket(history.bucket))
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def recency_gaps(self, q: torch.Tensor) -> torch.Tensor:
        """(B, T, C): steps since each concept was last practised, as of the state after step t.

        A concept practised at step t has gap 0; one not practised yet in the sequence has gap RECENCY_CAP;
        gaps are capped at RECENCY_CAP. `q` is the (B, T, C) required-concept multi-hot of the sequence
        (padding rows are all zero, so they never count as practice).
        """
        t = torch.arange(q.shape[1], device=q.device)[None, :, None].expand_as(q).long()
        last = torch.cummax(torch.where(q > 0, t, torch.full_like(t, -1)), dim=1).values
        return torch.where(last >= 0, t - last, torch.full_like(t, RECENCY_CAP)).clamp(max=RECENCY_CAP).to(q.dtype)

    def mastery_from_hidden(self, h: torch.Tensor, gap: torch.Tensor | None = None) -> torch.Tensor:
        z = self.mastery_head(h)
        if self.cfg.recency:
            if gap is None:
                raise ValueError("the recency head needs the gaps (see recency_gaps)")
            z = z + self.rec_a * torch.log1p(gap) + self.rec_b
        return torch.sigmoid(z)

    def state_mastery(self, h: torch.Tensor, history: History) -> torch.Tensor:
        """(B, T, C) mastery for every position of `history`, from its hidden states `h`."""
        return self.mastery_from_hidden(h, self.recency_gaps(history.q) if self.cfg.recency else None)

    def mastery(self, history: History) -> torch.Tensor:
        """(B, T, C): m_t in (0, 1), the mastery state after step t."""
        return self.state_mastery(self.encode(history), history)

    def mastery_last(self, history: History) -> torch.Tensor:
        """(B, C): the mastery after the last step of each row (the whole sequence when lengths is None)."""
        h = self.encode(history)
        if not self.cfg.recency:
            return self.mastery_from_hidden(self.last_state(h, history))
        return self.state_mastery(h, history)[self.last_index(history, h)]

    @staticmethod
    def last_index(history: History, h: torch.Tensor):
        last = (history.lengths - 1) if history.lengths is not None else torch.full(
            (h.shape[0],), h.shape[1] - 1, dtype=torch.long, device=h.device)
        return torch.arange(h.shape[0], device=h.device), last

    def last_state(self, h: torch.Tensor, history: History) -> torch.Tensor:
        return h[self.last_index(history, h)]

    # ---- next-item prediction ------------------------------------------------------------------
    def softmin(self, m: torch.Tensor, q_next: torch.Tensor) -> torch.Tensor:
        """Weighted softmin of mastery over the next item's concepts:
        s = -tau * log(sum_c q_c exp(-m_c / tau) / sum_c q_c).

        q_next is a float tensor, so gradients w.r.t. every entry (including zeros) are defined.
        """
        tau = self.cfg.tau
        num = (q_next * torch.exp(-m / tau)).sum(-1)
        den = q_next.sum(-1)
        return -tau * torch.log(num.clamp_min(1e-30) / den.clamp_min(1e-8))

    def next_logits(self, h: torch.Tensor, m: torch.Tensor, q_next: torch.Tensor, d_next: torch.Tensor) -> torch.Tensor:
        """Logit that the next item is answered correctly, from the state (h, m) after the last step."""
        if self.free_head is not None:
            return self.free_head(torch.cat([h, self.question_embedding(q_next, d_next)], dim=-1)).squeeze(-1)
        s = self.softmin(m, q_next).clamp(1e-4, 1 - 1e-4)
        return torch.log(s) - torch.log1p(-s) - self.beta * d_next      # logit(s) - beta * d'

    def step_logits(self, history: History, q_next: torch.Tensor, d_next: torch.Tensor) -> torch.Tensor:
        """(B, T) logits: position t predicts q_next[:, t], d_next[:, t] from the state after step t."""
        h = self.encode(history)
        return self.next_logits(h, self.state_mastery(h, history), q_next, d_next)

    def predict(self, history: History, q_next: torch.Tensor, d_next: torch.Tensor) -> torch.Tensor:
        """(B,) P(correct) on the next item (q_next (B, C), d_next (B,)), from the state after the last step."""
        h = self.encode(history)
        h_last = self.last_state(h, history)
        m_last = self.mastery_from_hidden(h_last) if not self.cfg.recency else self.state_mastery(h, history)[self.last_index(history, h)]
        return torch.sigmoid(self.next_logits(h_last, m_last, q_next, d_next))

    # ---- introspection -------------------------------------------------------------------------
    def decay_rates(self) -> torch.Tensor:
        """softplus(theta) per layer and head, shape (layers, heads)."""
        return torch.stack([b.attn.decay() for b in self.blocks]).detach()

    def config(self) -> dict:
        return asdict(self.cfg)


def save_weights(model: GlassKT, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_model(weights_path: str | Path, config: dict, device: str = "cpu") -> GlassKT:
    """Rebuild a model from its constructor config (the "model" block of config.json) and load weights."""
    model = GlassKT(**config)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    return model.to(device).eval()

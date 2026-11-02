"""GlassKTEngine: the trained model behind the contract in ml/glasskt/CLAUDE.md.

Weights and config are loaded once in __init__ (CPU, eval mode, one thread). Every call runs one
forward pass over the verified history (at most 50 steps). A wrong answer is attributed with the
margin rule: blame the weakest prerequisite candidate if it is weaker than the asked concept by
more than `delta` (from config.json), else the asked concept.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import numpy as np
import torch

from .constants import COLD_START_MASTERY, COLD_START_STEPS, HISTORY_LIMIT, N_CONCEPTS, PREREQ_DEPTH
from .interactions import concept_evidence, fill_steps_since_last, validate_interaction
from .model import GlassKT, History, load_model, steps_bucket
from .qmatrix import QMatrix, load_qmatrix, qmatrix_sha256

log = logging.getLogger("glasskt.inference")

# artifacts/ sits next to src/ in the repo (editable install or the backend's sys.path fallback).
DEFAULT_WEIGHTS = Path(__file__).resolve().parents[2] / "artifacts" / "glasskt_weights.pt"
ALLOW_MISMATCH_ENV = "GLASSKT_ALLOW_QMATRIX_MISMATCH"


class QMatrixMismatchError(RuntimeError):
    """The Q-Matrix is not the one the weights were trained on."""


def margin_attribution(mastery: list[float], asked: int, candidates: list[int], delta: float) -> tuple[int, dict[int, float]]:
    """The margin rule. Returns (bottleneck, {candidate: mastery[asked] - mastery[candidate]}).

    If the weakest non-asked candidate p has mastery[p] < mastery[asked] - delta, it is the bottleneck;
    otherwise the asked concept is. Ties between candidates go to the earlier one in `candidates`.
    """
    scores = {c: mastery[asked] - mastery[c] for c in candidates}
    others = [c for c in candidates if c != asked]
    if others:
        weakest = min(others, key=lambda c: mastery[c])
        if mastery[weakest] < mastery[asked] - delta:
            return weakest, scores
    return asked, scores


DEFAULT_MIN_ATTEMPTS = 2


def gated_attribution(mastery: list[float], asked: int, candidates: list[int], evidence: list[int], delta: float,
                      min_attempts: int, enabled: bool = True) -> tuple[int, dict[int, float]]:
    """The evidence-gated margin rule. Returns (bottleneck, {candidate: mastery[asked] - mastery[candidate]}).

    A prerequisite candidate p (any candidate other than `asked`) may be blamed only if the student has at
    least `min_attempts` verified attempts on it (`evidence[p]`) AND mastery[p] < mastery[asked] - delta.
    Among those, the lowest mastery wins (ties go to the earlier candidate). Otherwise, or when `enabled`
    is False, the asked concept is blamed. With min_attempts 0 this is `margin_attribution`.
    """
    scores = {c: mastery[asked] - mastery[c] for c in candidates}
    if enabled:
        qualifying = [c for c in candidates if c != asked and evidence[c] >= min_attempts and mastery[c] < mastery[asked] - delta]
        if qualifying:
            return min(qualifying, key=lambda c: mastery[c]), scores
    return asked, scores


class GlassKTEngine:
    """Drop-in replacement for MockGlassKTEngine (same API, see CLAUDE.md)."""

    def __init__(
        self,
        weights_path: str | os.PathLike | None = None,
        q_matrix_path: str | os.PathLike | None = None,
        device: str = "cpu",
        window: int = HISTORY_LIMIT,
    ):
        """`window` is how many verified steps the engine keeps and reads (the contract's 50). Only
        diagnostics change it, to test a model trained on longer windows; the default is the contract."""
        if not isinstance(window, int) or window < 1:
            raise ValueError(f"window must be a positive int, got {window!r}")
        torch.set_num_threads(1)
        self.device = device
        self.window = window
        self.weights_path = Path(weights_path) if weights_path is not None else DEFAULT_WEIGHTS
        config_path = self.weights_path.with_name("config.json")
        for path in (self.weights_path, config_path):
            if not path.is_file():
                raise FileNotFoundError(f"GlassKT file not found: {path} (train with `make train`)")
        self.config: dict = json.loads(config_path.read_text(encoding="utf-8"))
        model_cfg = self.config["model"]
        if model_cfg.get("head") != "structured":
            raise ValueError("GlassKTEngine needs the structured head (the free head has no attribution)")
        if model_cfg["num_concepts"] != N_CONCEPTS:
            raise ValueError(f"weights are for {model_cfg['num_concepts']} concepts, engine needs {N_CONCEPTS}")
        self.model: GlassKT = load_model(self.weights_path, model_cfg, device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        attribution = self.config.get("attribution", {})
        self.prereq_blame_enabled = bool(attribution.get("prereq_blame_enabled", True))
        self.delta = float(attribution.get("delta", 0.0))
        self.min_attempts = int(attribution.get("min_attempts", DEFAULT_MIN_ATTEMPTS))
        self.qmatrix: QMatrix = load_qmatrix(q_matrix_path)
        trained_on = self.config.get("qmatrix_sha256")
        current = qmatrix_sha256(q_matrix_path)
        self.qmatrix_matches_training = trained_on == current
        if not self.qmatrix_matches_training:
            message = (f"Q-Matrix hash {current[:12]} differs from the one the weights were trained on "
                       f"({str(trained_on)[:12]}); retrain with `make synth train`")
            if os.environ.get(ALLOW_MISMATCH_ENV) != "1":
                raise QMatrixMismatchError(f"{message}, or set {ALLOW_MISMATCH_ENV}=1 to run anyway")
            log.warning("%s (running anyway: %s=1)", message, ALLOW_MISMATCH_ENV)

    # ---- the contract ------------------------------------------------------------------------
    def update_and_diagnose(self, history: list[dict], new_interaction: dict) -> dict:
        validate_interaction(new_interaction)
        # steps_since_last is optional; it is derived from the verified history when absent.
        verified, new = fill_steps_since_last([h for h in history if h.get("correct") in (0, 1)], new_interaction)
        if new["correct"] in (0, 1):
            verified.append(new)
        return self._diagnose(verified[-self.window:], new)

    def _diagnose(self, history: list[dict], interaction: dict) -> dict:
        """The one place output is computed (a correct == -1 call comes here with the old history).

        `history` is verified, capped at 50 and has steps_since_last filled in.
        """
        n_verified = len(history)
        candidates = self.candidates(interaction)
        if n_verified == 0:
            mastery = [COLD_START_MASTERY] * N_CONCEPTS
            return self._result(mastery, interaction["concept_id"], "cold_start",
                                {c: 1.0 - mastery[c] for c in candidates}, history)

        with torch.no_grad():
            hidden = self.model.encode(self._tensors(history))
            raw = self.model.mastery_from_hidden(hidden[:, -1])[0]       # state after the last step
        w = min(1.0, n_verified / COLD_START_STEPS)
        mastery = [round(COLD_START_MASTERY * (1 - w) + float(m) * w, 4) for m in raw]

        if interaction["correct"] == 0:
            bottleneck, scores = gated_attribution(mastery, interaction["concept_id"], candidates, concept_evidence(history),
                                                   self.delta, self.min_attempts, self.prereq_blame_enabled)
            return self._result(mastery, bottleneck, "attribution", scores, history)
        scores = {c: 1.0 - mastery[c] for c in candidates}
        bottleneck = min(candidates, key=lambda c: mastery[c])           # first min: ties go to candidate order
        return self._result(mastery, bottleneck, "lowest_mastery", scores, history)

    def model_mastery(self, history: list[dict]) -> list[float]:
        """The model's own mastery (15 floats, unrounded, no cold-start blend) after `history`.

        `history` is verified interactions with `steps_since_last` filled in, oldest first (1..50 steps).
        """
        with torch.no_grad():
            hidden = self.model.encode(self._tensors(history))
            return [float(m) for m in self.model.mastery_from_hidden(hidden[:, -1])[0]]

    def candidates(self, interaction: dict) -> list[int]:
        """concept_id, required concepts, then their prerequisites up to 2 levels (ties go in that order)."""
        return self.qmatrix.candidate_ids(interaction["concept_id"], _required(interaction), PREREQ_DEPTH)

    # ---- helpers -----------------------------------------------------------------------------
    @staticmethod
    def _result(mastery, bottleneck, source, scores, history) -> dict:
        return {
            "mastery_vector": mastery,
            "bottleneck_concept_id": int(bottleneck),
            "bottleneck_source": source,
            "bottleneck_scores": {str(c): round(float(s), 4) for c, s in scores.items()},
            "concept_evidence": concept_evidence(history),
            "history": history,
        }

    def _tensors(self, history: list[dict]) -> History:
        """A batch of one: (1, T) tensors from verified history dicts, oldest first."""
        T = len(history)
        q = np.zeros((1, T, N_CONCEPTS), dtype=np.float32)
        d = np.zeros((1, T), dtype=np.float32)
        correct = np.zeros((1, T), dtype=np.int64)
        gap = np.zeros((1, T), dtype=np.int64)
        for t, step in enumerate(history):
            q[0, t, _required(step)] = 1.0
            d[0, t] = step.get("difficulty", 0.0)
            correct[0, t] = step["correct"]
            gap[0, t] = step["steps_since_last"]
        dev = self.device
        return History(torch.from_numpy(q).to(dev), torch.from_numpy(d).to(dev),
                       torch.from_numpy(correct).to(dev), torch.from_numpy(steps_bucket(gap)).to(dev))


def _required(interaction: dict) -> list[int]:
    """Required concepts, or [concept_id] when the list is empty (the training convention)."""
    return list(interaction.get("required_concept_ids") or [interaction["concept_id"]])

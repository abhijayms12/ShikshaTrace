"""Deterministic mock evaluator (Day-1 stand-in for Member 3's Groq evaluator).

Keyword heuristics only. TODO(member-3): replace with prompt_evaluator.GroqPromptEvaluator.
"""
import re

from shared.constants import AffectState, compute_level
from shared.schemas import EvaluatorOutput

# Most specific first. TODO(member-3): the real evaluator uses the LLM, not keywords.
_CONCEPT_KEYWORDS: list[tuple[int, tuple[str, ...]]] = [
    (12, ("section formula", "divides", "internally", "externally")),
    (13, ("ratio", "k:1")),
    (11, ("collinear",)),
    (14, ("midpoint", "mid-point", "mid point")),
    (10, ("distance",)),
    (6, ("negative difference", "decreasing", "fractional difference", "negative d")),
    (8, ("which term", "find n", "number of terms", "how many terms")),
    (7, ("nth term", "n-th term", "a_n", "an =")),
    (9, ("sum of", "s_n", "sum formula")),
    (5, ("common difference", "first term")),
    (3, ("discriminant", "nature of roots")),
    (4, ("quadratic formula", "formula")),
    (1, ("middle term", "split", "sign")),
    (2, ("factor", "zero product", "grouping")),
    (0, ("standard form", "coefficient")),
]

_BEGGING = ("full solution", "final answer", "just give", "give me the answer",
            "solve it", "complete solution", "pura solution", "answer batao")
_URGENCY = ("fast", "jaldi", "due", "urgent", "quick")
_FRUSTRATED = ("😭", "😡", "frustrat", "irritat", "hate", "samajh nahi", "kuch samajh", "tired", "give up")
_CONFUSED = ("confus", "stuck", "not sure", "why", "?")
_CONFIDENT = ("i think", "my answer", "i got", "let me check", "hypothesis", "i verified")
_HYPOTHESIS = ("i think", "my hypothesis", "let me check", "self-check", "i verified")
_WRONG_HINTS = ("negative", "comes out", "doesn't match", "not matching", "wrong", "mismatch")
_RIGHT_HINTS = ("matches", "verified", "checks out", "it matches")


def _detect_concept(text: str) -> tuple[int, bool]:
    for concept_id, words in _CONCEPT_KEYWORDS:
        if any(w in text for w in words):
            return concept_id, True
    if "quadratic" in text:
        return 0, False
    if re.search(r"\bap\b", text) or "progression" in text or "arithmetic" in text:
        return 5, False
    if "coordinate" in text or "points" in text:
        return 10, False
    return 0, False


def _affect(text: str) -> AffectState:
    if any(w in text for w in _FRUSTRATED):
        return AffectState.FRUSTRATED
    if any(w in text for w in _URGENCY):
        return AffectState.RUSHED
    if any(w in text for w in _CONFIDENT):
        return AffectState.CONFIDENT
    return AffectState.CONFUSED


class MockPromptEvaluator:
    def evaluate(self, current_prompt: str, chat_history_summary: str = "") -> EvaluatorOutput:
        text = current_prompt.lower()
        concept_id, matched = _detect_concept(text)
        has_work = "=" in text
        hypothesis = any(w in text for w in _HYPOTHESIS)

        # Leakage intent: begging phrases and urgency raise LIS
        lis = 0.12
        if any(w in text for w in _BEGGING):
            lis += 0.55
        lis += 0.14 * sum(w in text for w in _URGENCY) if lis > 0.12 else 0.0
        if hypothesis:
            lis = max(0.0, lis - 0.08)
        lis = round(min(lis, 0.95), 2)

        # Specificity: showing work and numbers raises CSI
        csi = 0.20
        if has_work:
            csi += 0.30
        if len(re.findall(r"-?\d+(?:\.\d+)?", text)) >= 2:
            csi += 0.20
        if matched:
            csi += 0.18
        if hypothesis:
            csi += 0.10
        csi = round(min(csi, 1.0), 2)
        if lis >= 0.60:
            csi = min(csi, 0.20)

        # Correctness: only a student's written step can be verified; otherwise -1
        step = -1
        if has_work and any(w in text for w in _WRONG_HINTS):
            step = 0
        elif has_work and any(w in text for w in _RIGHT_HINTS):
            step = 1

        return EvaluatorOutput(
            identified_concept_id=concept_id,
            required_concept_ids=[concept_id],
            is_step_correct=step,
            estimated_difficulty=0.0,
            csi_score=csi,
            lis_score=lis,
            prompt_level=compute_level(csi, lis, hypothesis),
            affect_state=_affect(text),
        )

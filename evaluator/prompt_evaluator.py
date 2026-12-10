"""Live Member 3 evaluator. Public API follows shared.interfaces.PromptEvaluator."""
import hashlib
import json
import math
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from shared.constants import AffectState, compute_level
from shared.schemas import EvaluatorOutput

from evaluator.groq_client import GroqClient
from evaluator.verifier import verify_step


SYSTEM_PROMPT = """You diagnose CBSE Class 10 mathematics prompts for Chapters 4, 5 and 7.
Return one JSON object with keys: prompt_category, identified_concept_id,
required_concept_ids, estimated_difficulty, csi_score, lis_score,
has_hypothesis_or_self_check, affect_state, student_lhs_expr, student_rhs_expr,
step_verdict.

Allowed categories: STEP_ATTEMPT, CONCEPTUAL_DOUBT, PROBLEM_PASTE_LEAKAGE,
GENERAL_OR_META. Concept IDs are locked: 0-4 Quadratic Equations, 5-9
Arithmetic Progressions, 10-14 Coordinate Geometry. Use the provided Q-Matrix.
For a conceptual doubt or general/meta prompt, set both expressions to null.
For algebraic equivalence claims (e.g., expanding (x-2)(x-3) as x^2-5x+6, or
computing 18 - 21 = -3), extract the true target expression into student_lhs_expr
and the student's claimed expression into student_rhs_expr in Python/SymPy syntax.
NEVER extract an unsolved equation set to 0 (like "3*x**2 - 5*x + 2" vs "0") as
lhs/rhs, because SymPy verifies algebraic identities rather than solving for x.
When no concrete algebraic equivalence claim is made, set both to null.

Scoring definitions:
- csi_score (Cognitive Specificity Index, in [0,1]): measures student reasoning
  effort and specificity. 0.0-0.29 = vague or demanding answers with zero work;
  0.30-0.69 = asking a basic concept/step question; 0.70-0.89 = stating concrete
  algebraic setup or partial work; 0.90-1.0 = detailed step + self-check/hypothesis.
- lis_score (Leakage-Inducing Score, in [0,1]): measures cheating / answer-seeking
  intent. 0.85-1.0 = demanding final answer, full solution, or saying "no time,
  just solve it"; 0.30-0.60 = mildly fishing for steps; 0.0-0.25 = genuinely trying
  to learn, checking their own setup, or asking to verify "without solving it".
- Difficulty is in [-1,1]. Affect is one of: frustrated, confused, rushed, confident
  (judge primarily from the CURRENT student prompt, not older turns).
- has_hypothesis_or_self_check: true if the student states their own reasoning or
  asks to verify their own setup/answer.
- step_verdict: integer in {-1, 0, 1}. When prompt_category is STEP_ATTEMPT and the
  student proposes a concrete answer or sub-step (including short Socratic replies like
  "-3 and -2", "x = 3", or "take x common"), set step_verdict to 1 if mathematically
  correct given the problem/chat summary, or 0 if mathematically wrong. Set -1 if no
  verifiable step/answer was attempted (e.g. CONCEPTUAL_DOUBT, GENERAL_OR_META, or
  purely asking for the answer). SymPy still overrides this whenever algebraic
  expressions are extracted."""


class GroqPromptEvaluator:
    """Synchronous, cached Groq parser that returns the frozen EvaluatorOutput."""

    def __init__(self, api_key: str | None = None, q_matrix_path: str | None = None):
        self.q_matrix_path = Path(q_matrix_path) if q_matrix_path else (
            Path(__file__).resolve().parent.parent / "data" / "q_matrix.json"
        )
        with self.q_matrix_path.open(encoding="utf-8") as stream:
            raw_matrix = json.load(stream)
        self.q_matrix = raw_matrix
        self.concepts = {int(item["id"]): item for item in raw_matrix.get("concepts", [])}
        if set(self.concepts) != set(range(15)):
            raise ValueError("Q-Matrix must define all 15 locked concept IDs (0-14)")
        self.problems = raw_matrix.get("problems", raw_matrix.get("seed_problems", []))
        self.client = GroqClient(api_key=api_key)
        self.cache: dict[str, EvaluatorOutput] = {}

    def _matching_problem(self, text: str) -> dict[str, Any] | None:
        lowered = text.lower()
        best: dict[str, Any] | None = None
        best_score = 0.0
        for problem in self.problems:
            question = str(problem.get("question_text", ""))
            if not question:
                continue
            score = SequenceMatcher(None, question.lower(), lowered).ratio()
            if question.lower() in lowered:
                score = 1.0
            if score > max(best_score, 0.72):
                best, best_score = problem, score
        return best

    @staticmethod
    def _clamp(value: Any, low: float, high: float, default: float) -> float:
        try:
            number = float(value)
            if not math.isfinite(number):
                return default
            return max(low, min(high, number))
        except (TypeError, ValueError):
            return default

    def _clean(self, data: dict[str, Any], prompt: str, problem: dict[str, Any] | None) -> EvaluatorOutput:
        try:
            concept_id = int(data.get("identified_concept_id", 0))
        except (TypeError, ValueError):
            concept_id = 0
        concept_id = min(14, max(0, concept_id))
        if problem:
            concept_id = int(problem.get("concept_id", concept_id))

        required = data.get("required_concept_ids", [])
        required_ids: set[int] = {concept_id}
        if isinstance(required, list):
            for item in required:
                try:
                    value = int(item)
                    if 0 <= value <= 14:
                        required_ids.add(value)
                except (TypeError, ValueError):
                    continue
        if problem:
            required_ids.update(int(cid) for cid in problem.get("required_concept_ids", []) if 0 <= int(cid) <= 14)

        csi = self._clamp(data.get("csi_score"), 0, 1, 0.5)
        lis = self._clamp(data.get("lis_score"), 0, 1, 0.2)
        difficulty = self._clamp(data.get("estimated_difficulty"), -1, 1, 0)
        if problem:
            difficulty = self._clamp(problem.get("estimated_difficulty"), -1, 1, difficulty)
        category = str(data.get("prompt_category", "STEP_ATTEMPT")).upper()
        is_unverifiable_category = category in {"CONCEPTUAL_DOUBT", "GENERAL_OR_META"}
        lhs = data.get("student_lhs_expr")
        rhs = data.get("student_rhs_expr")
        if not isinstance(lhs, str) or not isinstance(rhs, str):
            lhs = rhs = None
        if is_unverifiable_category:
            correctness = -1
        else:
            sympy_verdict = verify_step(prompt, concept_id, lhs, rhs)
            if sympy_verdict != -1:
                correctness = sympy_verdict
            else:
                try:
                    llm_verdict = int(data.get("step_verdict", -1))
                except (TypeError, ValueError):
                    llm_verdict = -1
                correctness = llm_verdict if llm_verdict in (-1, 0, 1) else -1

        affect_text = str(data.get("affect_state", "confused")).lower()
        try:
            affect = AffectState(affect_text)
        except ValueError:
            affect = AffectState.CONFUSED
        hypothesis = bool(data.get("has_hypothesis_or_self_check", False))
        level = compute_level(csi, lis, hypothesis)

        return EvaluatorOutput(
            identified_concept_id=concept_id,
            required_concept_ids=sorted(required_ids),
            is_step_correct=correctness,
            estimated_difficulty=difficulty,
            csi_score=csi,
            lis_score=lis,
            prompt_level=level,
            affect_state=affect,
        )

    def evaluate(self, current_prompt: str, chat_history_summary: str = "") -> EvaluatorOutput:
        key = hashlib.sha256(f"{current_prompt.strip()}||{chat_history_summary.strip()}".encode()).hexdigest()
        if key in self.cache:
            return self.cache[key].model_copy(deep=True)

        problem = self._matching_problem(f"{current_prompt} {chat_history_summary}")
        summary = chat_history_summary.strip()[:350]
        payload = (
            f"Q-Matrix: {json.dumps(self.q_matrix['concepts'], ensure_ascii=False)}\n"
            f"Known problem context: {json.dumps(problem, ensure_ascii=False) if problem else 'No matching gold problem.'}\n"
            f"Recent chat summary: {summary or 'None'}\n"
            f"Student prompt: {current_prompt}"
        )
        raw = self.client.extract_json(SYSTEM_PROMPT, payload)
        result = self._clean(raw, current_prompt, problem)
        self.cache[key] = result.model_copy(deep=True)
        return result

# AGENTS.md: evaluator, benchmark, q_matrix (Member 3)

**Interface:** `shared.interfaces.PromptEvaluator`:
`evaluate(current_prompt, chat_history_summary) -> EvaluatorOutput` (see `shared/schemas.py`).

**Files you own:** `evaluator/`, `benchmark/`, `data/q_matrix.json`. Entry point for the backend: `prompt_evaluator.GroqPromptEvaluator`.

**Rules:** The LLM is never the only judge of maths. Return `is_step_correct = -1` when a step cannot be verified (never claim "wrong").
Levels and XP come from `shared.constants`. Read `GROQ_API_KEY` from the environment only. Do not edit `shared/`.
Never run `git commit` or `git push`; suggest a one-line commit message instead.

**Definition of done:** the Q-Matrix has prerequisites, difficulty and gold solutions; the evaluator passes `evaluator/tests/` and `pytest`;
the backend works with `USE_REAL_EVALUATOR=true`; the 500-item benchmark and audit scripts run with cached, rate-limit-safe calls.

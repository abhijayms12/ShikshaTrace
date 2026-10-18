# Member 3: Prompt Evaluator, Affect and Benchmark

**Folders:** `evaluator/`, `benchmark/`, `data/q_matrix.json`, `data/benchmark/`. Spec: handbook section "Member 3".

## Deliverables
- `data/q_matrix.json`: per concept, name, prerequisites, misconception, Socratic question; per problem, required concepts, difficulty and a gold solution.
- `evaluator/prompt_evaluator.py` (Groq, strict JSON) with sympy-grounded correctness.
- `cbse_500_benchmark.json` (3 turns per item) and `run_audit.py`.

## Interface to implement
`shared.interfaces.PromptEvaluator`:
```python
evaluate(current_prompt, chat_history_summary) -> EvaluatorOutput
```
Fields: `identified_concept_id`, `required_concept_ids`, `is_step_correct` (1/0/-1), `estimated_difficulty` (-1..1), `csi_score`, `lis_score`, `prompt_level`, `affect_state`.
Use `shared.constants.compute_level` and `compute_xp`; XP is computed by the backend.

## Mock to replace
`evaluator/mock.py` (`MockPromptEvaluator`). Real class: `GroqPromptEvaluator` in `prompt_evaluator.py`; set `USE_REAL_EVALUATOR=true`.

## Dependencies
- Needs Member 5's exact GPT system prompt by Day 2 (for the audit). Otherwise self-contained.
- Needed by Members 1, 2 (Q-Matrix, prerequisite graph) and Member 4 (evaluator).

## Checklist
- [ ] **Days 1-2:** finalise the Q-Matrix (review the draft prerequisites); hand it over on Day 1.
- [ ] **Days 3-4:** Groq evaluator with Pydantic schema; step verification (gold solution, sympy); `-1` when unverifiable.
- [ ] **Day 4:** first working evaluator to Member 4.
- [ ] **Days 5-6:** 50 gold seeds, expand to 500 items (English and Hinglish); caching and exponential backoff.
- [ ] **Days 7-10:** label the 100-prompt test set (independently from Member 5); evaluator reliability (precision, recall, F1, kappa).
- [ ] **Days 11-14:** run the 500-item audit on 4 models; sycophancy, leakage and fidelity tables; freeze.

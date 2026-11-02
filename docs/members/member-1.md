# Member 1: GlassKT and Diagnostic Engine

**Folder:** `ml/glasskt/`. Spec: handbook section "Member 1".

## Deliverables
- Trained `glasskt_weights.pt` and `inference.py` with a `GlassKTEngine` class.
- CSV of baseline-vs-GlassKT metrics (BKT, DKT, DKVMN, SAKT, AKT, GlassKT; AUC, F1, accuracy, RMSE; 5-fold CV).
- Hyperparameter sensitivity (one setting at a time) and explainability faithfulness numbers.

## Interface to implement
The contract is `ml/glasskt/CLAUDE.md` (frozen; it wins over this file). `shared.interfaces.MasteryEngine` mirrors it:
```python
GlassKTEngine(weights_path=None, q_matrix_path=None, device="cpu").update_and_diagnose(history, new_interaction) -> dict
```
- `new_interaction`: `concept_id`, `required_concept_ids`, `correct` (1/0/-1), `difficulty` (-1..1, 0 if unknown), `steps_since_last` (optional).
- `steps_since_last` is derived from `history` when absent: steps since that `concept_id` last appeared (1 = previous step), 0 if never seen.
- Returns `mastery_vector` (15 floats, 4 dp), `bottleneck_concept_id`, `bottleneck_source` (`attribution` | `lowest_mastery` | `cold_start`),
  `bottleneck_scores`, `concept_evidence` (15 ints: verified attempts per concept in `history`; consumers such as the dashboard should treat a concept with evidence below 2 as barely observed and grey it out) and `history` (last 50 verified interactions).
- `bottleneck_scores` keys are strings, e.g. `{"3": 0.41}`. The whole output must survive `json.loads(json.dumps(out)) == out`.
- Cold start: no verified answers gives mastery all 0.50, source `cold_start`, bottleneck = `concept_id`. Otherwise
  `mastery = 0.5 * (1 - w) + model * w` with `w = min(1, n_verified / 5)`, so the first verified answer counts immediately.
- `correct == -1` returns the same output as computing on the unchanged history (same mastery, same history, bottleneck = lowest-mastery candidate).
- `correct == 0`: bottleneck by the evidence-gated margin rule over the asked concept, the required concepts and prerequisites up to 2 levels (the weakest prerequisite candidate that has at least `min_attempts` verified attempts and is weaker than the asked concept by more than `delta`, else the asked concept; `prereq_blame_enabled`, `delta` and `min_attempts` in `artifacts/config.json`). `correct == 1`: lowest-mastery candidate.
- Q-Matrix path: constructor argument, else env `SHIKSHA_QMATRIX`, else the repo-root `data/q_matrix.json` (Member 3's file, the single source of truth; the placeholder is only a test fixture). Prerequisites come from the Q-Matrix.
- Member 4 stores the returned history at Redis key `student:{id}:history` and the mastery at `student:{id}:mastery`.
- Inference under 10 ms on CPU (P95) with a history of 50. Core deps: torch and numpy only.

## Mock to replace
`glasskt.MockGlassKTEngine` (`ml/glasskt/src/glasskt/mock_engine.py`) has the exact final API; the contract tests in `ml/glasskt/tests/test_contract.py`
must pass for any engine class. The real class is `glasskt.GlassKTEngine` (`ml/glasskt/src/glasskt/inference.py`, re-exported by `ml/glasskt/inference.py`); set `USE_REAL_GLASSKT=true` to test it in the backend.
The legacy `MockMasteryEngine` adapter is deleted; the backend uses the history signature.

## Dependencies
- Needs Member 3's Q-Matrix (already drafted in `data/q_matrix.json`).
- Needed by Member 2 (simulator, Day 5) and Member 4 (inference in FastAPI).

## Checklist
- [ ] **Days 1-2:** share the mock (done); write the model architecture (Rasch embedding, decay attention, 64 to 15 sigmoid).
- [ ] **Days 3-4:** prepare ASSISTments sequences and the synthetic 1,000-student trace; difficulty zeroed in ~20% of rows.
- [ ] **Day 5:** first trained GlassKT and `GlassKTEngine` to Members 2 and 4.
- [ ] **Days 5-6:** train baselines on Colab; bottleneck attribution (done: margin rule, the closed form of the softmin gradient; `eval/bottleneck_recovery.py` measures it).
- [ ] **Days 7-10:** final weights land with Member 4; contract tests pass with `USE_REAL_GLASSKT=true`.
- [ ] **Days 11-14:** comparison tables and graphs; faithfulness study; freeze.

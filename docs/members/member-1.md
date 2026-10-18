# Member 1: GlassKT and Diagnostic Engine

**Folder:** `ml/glasskt/`. Spec: handbook section "Member 1".

## Deliverables
- Trained `glasskt_weights.pt` and `inference.py` with a `GlassKTEngine` class.
- CSV of baseline-vs-GlassKT metrics (BKT, DKT, DKVMN, SAKT, AKT, GlassKT; AUC, F1, accuracy, RMSE; 5-fold CV).
- Hyperparameter sensitivity (one setting at a time) and explainability faithfulness numbers.

## Interface to implement
`shared.interfaces.MasteryEngine`:
```python
update_and_diagnose(mastery: list[float], interaction: Interaction) -> tuple[list[float], int]
```
- `Interaction`: `concept_id`, `required_concept_ids`, `is_step_correct` (1/0/-1), `estimated_difficulty` (-1..1, 0 if unknown).
- `-1` must leave mastery unchanged. Bottleneck search = concept + prerequisites up to 2 levels (from `data/q_matrix.json`).

## Mock to replace
`ml/glasskt/mock.py` (`MockMasteryEngine`). Real class goes in `inference.py`; set `USE_REAL_GLASSKT=true` to test it in the backend.

## Dependencies
- Needs Member 3's Q-Matrix (already drafted in `data/q_matrix.json`).
- Needed by Member 2 (simulator, Day 5) and Member 4 (inference in FastAPI).

## Checklist
- [ ] **Days 1-2:** share the mock (done); write the model architecture (Rasch embedding, decay attention, 64 to 15 sigmoid).
- [ ] **Days 3-4:** prepare ASSISTments sequences and the synthetic 1,000-student trace; difficulty zeroed in ~20% of rows.
- [ ] **Day 5:** first trained GlassKT and `GlassKTEngine` to Members 2 and 4.
- [ ] **Days 5-6:** train baselines on Colab; bottleneck attribution via gradients.
- [ ] **Days 7-10:** final weights land with Member 4; contract tests pass with `USE_REAL_GLASSKT=true`.
- [ ] **Days 11-14:** comparison tables and graphs; faithfulness study; freeze.

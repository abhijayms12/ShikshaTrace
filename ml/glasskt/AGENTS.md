# AGENTS.md: ml/glasskt (Member 1)

**Interface:** `shared.interfaces.MasteryEngine`:
`update_and_diagnose(mastery: list[float], interaction: Interaction) -> (new_mastery, bottleneck_id)`.

**Files you own:** everything in `ml/glasskt/` (`model.py`, `train.py`, `inference.py`, `mock.py`, `tests/`).
Entry point for the backend: `inference.GlassKTEngine`.

**Rules:** `is_step_correct == -1` leaves mastery unchanged. The bottleneck search includes prerequisites (up to 2 levels) from `data/q_matrix.json`.
Train only on inputs available at runtime. Do not edit `shared/`. Never run `git commit` or `git push`; suggest a one-line commit message instead.

**Definition of done:** `GlassKTEngine` passes `ml/glasskt/tests/` and `pytest`; the backend works with `USE_REAL_GLASSKT=true`;
`glasskt_weights.pt` and a baseline-vs-GlassKT metrics CSV are delivered; inference under 10 ms.

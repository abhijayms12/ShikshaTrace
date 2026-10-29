# AGENTS.md: ml/glasskt (Member 1)

**Contract:** `CLAUDE.md` in this folder is frozen and wins over this file. Interface:
`shared.interfaces.MasteryEngine`: `update_and_diagnose(history: list[dict], new_interaction: dict) -> dict`.

**Files you own:** everything in `ml/glasskt/` (`src/glasskt/`, `model.py`, `train.py`, `inference.py`, `tests/`, `eval/`).
Entry point for the backend: `ml.glasskt.inference.GlassKTEngine` (re-exported from `src/glasskt/inference.py`).

**Rules:** a `correct == -1` step leaves mastery and history unchanged. The bottleneck search includes prerequisites (up to 2 levels) from `data/q_matrix.json`.
Train only on inputs available at runtime. Do not edit `shared/`. Never run `git commit` or `git push`; suggest a one-line commit message instead.

**Definition of done:** `GlassKTEngine` passes `ml/glasskt/tests/` and `pytest`; the backend works with `USE_REAL_GLASSKT=true`;
`glasskt_weights.pt` and a baseline-vs-GlassKT metrics CSV are delivered; inference under 10 ms.

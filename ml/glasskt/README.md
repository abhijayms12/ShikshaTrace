# GlassKT (Member 1)

Knowledge-tracing engine for ShikshaTrace. It turns a student's verified answer
history into a 15-concept mastery vector and names the concept most likely
holding them back.

Status: the trained `GlassKTEngine` implements the full API. `MockGlassKTEngine`
(simple rule-based update, same API) is still there for tests and offline use.

```bash
pip install -e ./ml/glasskt     # from the repo root
cd ml/glasskt && make test
make synth      # 1,000 synthetic students, folds and sanity plots (needs the [eval] extra)
make train      # GlassKT on fold 0 -> artifacts/glasskt_weights.pt, config.json, results/*.csv
make train-free # ablation with the free prediction head
```

- The frozen rules are in [CLAUDE.md](CLAUDE.md). They win over every other doc.
- Integration notes and an example call are in [HANDOFF.md](HANDOFF.md).
- `tests/test_contract.py` is the contract every engine class must pass.
- `GlassKTEngine` (`src/glasskt/inference.py`) is the trained engine; the backend imports it as
  `ml.glasskt.inference.GlassKTEngine`. `make bench` measures its latency (`eval/benchmark.py`); `make diag` runs the attribution diagnostics (`eval/attribution_diag.py`), `make sweep` the sample-complexity sweep (`eval/sample_complexity.py`) and `make calibration` the mastery calibration by evidence (`eval/calibration.py`).
- `glasskt.synth.SimStudent` is a steppable simulated student for RL environments (see HANDOFF.md).
- The Q-Matrix is Member 3's repo-root `data/q_matrix.json` (override with `SHIKSHA_QMATRIX`).
  The old placeholder is only a test fixture.
- `src/glasskt/synth.py` is the synthetic student generator; see the "Synthetic data" section of CLAUDE.md.
- `src/glasskt/model.py` and `src/glasskt/train.py` are the structured-head GlassKT model and its
  training; see the "Model and training" section of CLAUDE.md. `inference.py` wraps them as the engine.
- Member spec: `docs/members/member-1.md`.

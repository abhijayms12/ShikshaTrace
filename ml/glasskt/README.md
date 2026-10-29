# GlassKT (Member 1)

Knowledge-tracing engine for ShikshaTrace. It turns a student's verified answer
history into a 15-concept mastery vector and names the concept most likely
holding them back.

Status: scaffold. `MockGlassKTEngine` implements the full API with a simple
rule-based update, so Members 2 and 4 can integrate now. The trained
`GlassKTEngine` (`inference.py`) will replace it behind the same API.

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
- `mock.py` is a legacy adapter: it keeps `ml.glasskt.mock.MockMasteryEngine`
  (old `(mastery, interaction)` signature, used by `backend/app/pipeline.py`)
  working on top of the new engine until Member 4 migrates.
- The bundled Q-Matrix is a placeholder (`"placeholder": true`). Point
  `SHIKSHA_QMATRIX` at the real `data/q_matrix.json` to use the team's version.
- `src/glasskt/synth.py` is the synthetic student generator; see the "Synthetic data" section of CLAUDE.md.
- `src/glasskt/model.py` and `src/glasskt/train.py` are the structured-head GlassKT model and its
  training; see the "Model and training" section of CLAUDE.md. `inference.py` does not wrap them yet.
- Member spec: `docs/members/member-1.md`.

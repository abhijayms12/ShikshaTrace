# glasskt

Knowledge-tracing engine for ShikshaTrace (Member 1). It turns a student's
verified answer history into a 15-concept mastery vector and names the concept
most likely holding them back.

Status: scaffold. `MockGlassKTEngine` implements the full API with a simple
rule-based update, so Members 2 and 4 can integrate now. The trained
`GlassKTEngine` will replace it behind the same API.

```bash
pip install -e ./glasskt     # from the repo root
cd glasskt && make test
```

- The frozen rules are in [CLAUDE.md](CLAUDE.md).
- Integration notes and an example call are in [HANDOFF.md](HANDOFF.md).
- `tests/test_contract.py` is the contract every engine class must pass.
- The bundled Q-Matrix is a placeholder (`"placeholder": true`). Point
  `SHIKSHA_QMATRIX` at the real `data/q_matrix.json` to use the team's version.

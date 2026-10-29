# GlassKT handoff (Members 2 and 4)

Package: `ml/glasskt/`. The frozen rules are in [CLAUDE.md](CLAUDE.md) and win
over any other doc.

## Install

```bash
pip install -e ./ml/glasskt
```

## What exists today

`MockGlassKTEngine` has the exact final API. The trained `GlassKTEngine` is not
built yet; when it lands it is a drop-in replacement, so write your code against
the call shape below and swap the class name then.

`ml.glasskt.mock.MockMasteryEngine` still works for `backend/app/pipeline.py`
(old `(mastery, interaction) -> (mastery, bottleneck)` signature). It is a thin
adapter over the new engine's rules and goes away when Member 4 migrates.

## Example call

```python
from glasskt import MockGlassKTEngine   # later: GlassKTEngine

engine = MockGlassKTEngine()            # weights_path=None, q_matrix_path=None, device="cpu"

history = []                            # Member 4: load from Redis key student:{id}:history
new_interaction = {
    "concept_id": 8,                    # AP_FIND_N
    "required_concept_ids": [8, 7],
    "correct": 0,                       # 1 right, 0 wrong, -1 unverifiable
    "difficulty": 0.0,                  # [-1, 1], 0 means unknown
    # "steps_since_last": 1,           # optional; derived from the history when absent
}

out = engine.update_and_diagnose(history, new_interaction)

out["mastery_vector"]         # 15 floats in 0..1, 4 dp
out["bottleneck_concept_id"]  # int, always concept_id, a required concept, or a prerequisite of those
out["bottleneck_source"]      # "attribution" | "lowest_mastery" | "cold_start"
out["bottleneck_scores"]      # {"8": 0.51, "7": 0.5, "5": 0.5, "6": 0.5} string keys, JSON-safe
out["history"]                # last 50 verified interactions
```

## Member 4: storage

After every call, write both values back:

| Redis key | Value |
|---|---|
| `student:{id}:history` | `out["history"]` (JSON list of interaction dicts) |
| `student:{id}:mastery` | `out["mastery_vector"]` |

Pass the stored history back in on the next call. The whole output survives
`json.loads(json.dumps(out)) == out`; `bottleneck_scores` keys are strings for
that reason.

Rules that matter for storage:

- No verified answers yet (`n_verified == 0`): mastery is all 0.50, source is
  `"cold_start"`, bottleneck is `concept_id`.
- The first verified answer counts immediately: mastery is blended
  `0.5 * (1 - w) + model * w` with `w = min(1, n_verified / 5)`, so it moves off
  0.50 right away and is fully model-driven from the fifth answer.
- `correct == -1` returns the same mastery and history as a recompute on the
  stored history. Do not update the error streak either.
- `steps_since_last` is optional. Leave it out and the engine derives it from
  the stored history (steps since that concept last appeared, 0 if never seen).
  The `Interaction` schema in `shared/schemas.py` needs no change.

## Member 2: using the output

Use `mastery_vector` as the 15-dim mastery part of the PathForge state and
`bottleneck_concept_id` as the concept to target. The mock returns
`"lowest_mastery"` as the source even after wrong answers; the real engine
returns `"attribution"` there.

## Q-Matrix

The engine reads the Q-Matrix from the constructor argument, else the env var
`SHIKSHA_QMATRIX`, else a bundled placeholder. To use the team's real file:

```bash
export SHIKSHA_QMATRIX=data/q_matrix.json
```

## Shared protocol change (needs Member 4 review)

`shared/interfaces.py` `MasteryEngine` now declares
`update_and_diagnose(history: list[dict], new_interaction: dict) -> dict`. That
is a separate commit in this PR. The backend still uses the old signature and is
not edited here; a PR comment lists what Member 4 must change.

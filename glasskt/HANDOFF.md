# glasskt handoff (Members 2 and 4)

## Install

```bash
pip install -e ./glasskt
```

## What exists today

`MockGlassKTEngine` has the exact final API. The trained `GlassKTEngine` is not
built yet; when it lands it will be a drop-in replacement, so write your code
against the call shape below and swap the class name then.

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
    "steps_since_last": 1,
}

out = engine.update_and_diagnose(history, new_interaction)

out["mastery_vector"]         # 15 floats in 0..1, 4 dp
out["bottleneck_concept_id"]  # int, always concept_id, a required concept, or a prerequisite of those
out["bottleneck_source"]      # "attribution" | "lowest_mastery" | "cold_start"
out["bottleneck_scores"]      # {concept_id: score} for the candidates
out["history"]                # last 50 verified interactions
```

## Member 4: storage

After every call, write both values back:

| Redis key | Value |
|---|---|
| `student:{id}:history` | `out["history"]` (JSON list of interaction dicts) |
| `student:{id}:mastery` | `out["mastery_vector"]` |

Pass the stored history back in on the next call. An empty or missing history
means a new student: mastery is all 0.50 and the source is `"cold_start"`.
When `correct` is `-1` the returned mastery and history are unchanged, so do
not update the error streak either.

## Member 2: using the output

Use `mastery_vector` as the 15-dim mastery part of the PathForge state and
`bottleneck_concept_id` as the concept to target. The mock returns
`"lowest_mastery"` as the source even after wrong answers; the real engine will
return `"attribution"` there.

## Q-Matrix

The engine reads the Q-Matrix from the constructor argument, else the env var
`SHIKSHA_QMATRIX`, else a bundled placeholder. To use the team's real file:

```bash
export SHIKSHA_QMATRIX=data/q_matrix.json
```

## Contract details to know

See [CLAUDE.md](CLAUDE.md) for the frozen rules. Readings the mock adopts,
worth confirming:

- The "empty history gives all 0.50" rule applies to the `history` argument.
  The very first verified answer is stored in the returned history but not yet
  reflected in the returned mastery; it shows once a second answer exists. This
  keeps mastery a function of the stored history, so a later `-1` call cannot
  move it.
- "Candidates" means the interaction's `concept_id`, its required concepts, and
  their prerequisites up to 2 levels. Ties go to `concept_id` first.
- `bottleneck_scores` has int keys. After a JSON round-trip (Redis) they become
  strings, so convert with `{int(k): v for k, v in scores.items()}` if you read
  them back.

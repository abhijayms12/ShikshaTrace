# glasskt: frozen rules

These rules are frozen. All future work in this package must follow them. If a
rule needs to change, the whole team agrees first and this file is updated in
the same change.

## Concepts

15 concepts, IDs 0-14:

| ID | Name |
|---|---|
| 0 | QUAD_STD_FORM |
| 1 | QUAD_SIGN_RULES |
| 2 | QUAD_FACTORIZATION |
| 3 | QUAD_DISCRIMINANT |
| 4 | QUAD_FORMULA |
| 5 | AP_COMMON_DIFF |
| 6 | AP_NEG_FRAC_DIFF |
| 7 | AP_NTH_TERM |
| 8 | AP_FIND_N |
| 9 | AP_SUM_FORMULA |
| 10 | COORD_DISTANCE |
| 11 | COORD_COLLINEARITY |
| 12 | COORD_SECTION_PAIRING |
| 13 | COORD_FIND_RATIO |
| 14 | COORD_MIDPOINT |

## Interaction dict

```
{
  "concept_id": int,
  "required_concept_ids": list[int],
  "correct": int,          # 1, 0, or -1 (unverifiable)
  "difficulty": float,     # [-1, 1], 0 means unknown
  "steps_since_last": int,   # optional, derived when absent (see below)
}
```

`steps_since_last` is optional. If it is absent (or null), the engine derives it
from the verified history: the number of steps since that `concept_id` last
appeared (1 means the previous step), or 0 if it was never seen. An explicit
value is kept as given. The returned history always carries the field. A value
that is given must be a non-negative int. Every engine uses
`glasskt.interactions.fill_steps_since_last` for this.

## API

```python
GlassKTEngine(weights_path=None, q_matrix_path=None, device="cpu")
    .update_and_diagnose(history, new_interaction) -> {
        "mastery_vector": [15 floats, each 0..1, rounded to 4 dp],
        "bottleneck_concept_id": int,
        "bottleneck_source": "attribution" | "lowest_mastery" | "cold_start",
        "bottleneck_scores": {str(concept_id): float},   # string keys, JSON-safe
        "history": [last 50 verified interactions],
    }
```

The whole output must survive `json.loads(json.dumps(out)) == out`, because
Member 4 stores it in Redis. That is why `bottleneck_scores` keys are strings
(for example `{"3": 0.41}`).

## Behaviour rules

`n_verified` is the number of verified (`correct` 0 or 1) interactions in the
history after `new_interaction` is added (capped at 50), so the first verified
answer counts immediately.

- `n_verified == 0`: mastery is all 0.50, source is "cold_start", and the
  bottleneck is `concept_id`.
- Otherwise: `mastery = 0.5 * (1 - w) + model * w`, where
  `w = min(1, n_verified / 5)`.
- `correct == -1`: `new_interaction` is not added. The output is exactly what
  computing on the unchanged history gives (same mastery, same history,
  bottleneck = lowest-mastery candidate). Implementations must run the same
  internal function for both paths so they cannot diverge. With no verified
  history this is a cold start.
- `correct == 0`: bottleneck comes from gradient attribution over the required
  concepts plus their prerequisites up to 2 levels.
- `correct == 1`: bottleneck is the lowest-mastery candidate.

Clarifications adopted in the mock and the contract test (change them here
first if the team disagrees):

- "Candidates" means `concept_id`, the `required_concept_ids`, and the
  prerequisites of those up to 2 levels.
- Bottleneck ties go to `concept_id`, then the required concepts, then the
  prerequisites (matches the old `ml/glasskt/mock.py`).
- The mock's `model` is the rule-based update replayed over the history from
  0.50: right gives `m += 0.1 * (1 - m)`, wrong gives `m -= 0.1 * m`. The mock
  reports "lowest_mastery" even after a wrong answer; the real engine reports
  "attribution" there.
- `ml/glasskt/mock.py` (`MockMasteryEngine`) is a legacy adapter with the old
  `(mastery, interaction)` signature for `backend/app/pipeline.py`. It is not
  part of this contract and goes away when Member 4 migrates.

## Q-Matrix path

Resolution order: the constructor argument, then the env var
`SHIKSHA_QMATRIX`, then the bundled `data/q_matrix_placeholder.json`
(shipped inside the package at `src/glasskt/data/`).

## Integration

Member 4 stores the returned history at Redis key `student:{id}:history` and
the mastery at `student:{id}:mastery`.

`shared/interfaces.py` `MasteryEngine` mirrors this API
(`update_and_diagnose(history, new_interaction) -> dict`).

## Performance

Inference latency must stay under 10 ms on CPU (P95) with a history of 50.

## Dependencies

- Core: torch and numpy only.
- Extra `[train]`: pandas, scikit-learn.
- Extra `[eval]`: matplotlib, seaborn, scipy.

## Data and seeds

- Seeds: 42.
- Raw data in `data/raw` is gitignored.
- Weights in `artifacts/` are committed.

## Docs style

Never use em dashes in docs.

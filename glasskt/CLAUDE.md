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
  "steps_since_last": int,
}
```

## API

```python
GlassKTEngine(weights_path=None, q_matrix_path=None, device="cpu")
    .update_and_diagnose(history, new_interaction) -> {
        "mastery_vector": [15 floats, each 0..1, rounded to 4 dp],
        "bottleneck_concept_id": int,
        "bottleneck_source": "attribution" | "lowest_mastery" | "cold_start",
        "bottleneck_scores": {int: float},
        "history": [last 50 verified interactions],
    }
```

## Behaviour rules

- `correct == -1`: mastery and history are unchanged. Bottleneck is the
  lowest-mastery candidate.
- `correct == 0`: bottleneck comes from gradient attribution over the required
  concepts plus their prerequisites up to 2 levels.
- `correct == 1`: bottleneck is the lowest-mastery candidate.
- Empty history: mastery is all 0.50, source is "cold_start", and the
  bottleneck is `concept_id`.
- Cold start blend: `final = 0.5 * (1 - w) + model * w`, where
  `w = min(1, n_verified / 5)`.

Clarifications adopted in the mock and the contract test (change them here
first if the team disagrees):

- "Candidates" means `concept_id`, the `required_concept_ids`, and the
  prerequisites of those up to 2 levels.
- "Empty history" refers to the `history` argument. The returned mastery is
  all 0.50 even when `new_interaction` is verified; that interaction is
  still appended to the returned history.
- Mastery must be a pure function of the returned history, otherwise a later
  `correct == -1` call (which returns that history unchanged) would move it.
  So the mock keeps mastery at all 0.50 while the returned history holds at
  most one verified interaction; the first answer shows up once a second one
  exists. The contract test `test_unverifiable_right_after_cold_start_changes_nothing`
  guards this for every engine.
- Bottleneck ties go to `concept_id`, then the required concepts, then the
  prerequisites (matches `ml/glasskt/mock.py`).
- `n_verified` in the blend counts the verified interactions in the `history`
  argument.

## Q-Matrix path

Resolution order: the constructor argument, then the env var
`SHIKSHA_QMATRIX`, then the bundled `data/q_matrix_placeholder.json`
(shipped inside the package at `src/glasskt/data/`).

## Integration

Member 4 stores the returned history at Redis key `student:{id}:history` and
the mastery at `student:{id}:mastery`.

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

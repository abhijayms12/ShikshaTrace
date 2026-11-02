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
        "concept_evidence": [15 ints],                   # verified attempts per concept in `history`
        "history": [last 50 verified interactions],
    }
```

`concept_evidence[c]` counts the verified steps in the returned `history` that required concept `c`
(each required concept of a step is one attempt; a step whose required list is empty counts its own
concept; a repeated id in one step counts once). It is additive: it is derived from `history`, so
Member 4 does not have to store it. A `correct == -1` call returns the same value as a recompute on
the unchanged history, and a cold start returns 15 zeros. A consumer should treat a concept with
evidence below 2 as barely observed (the dashboard greys it out).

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
- `correct == 0`: bottleneck comes from the evidence-gated margin rule (see "Engine and
  simulator") over the candidates: the asked concept, the required concepts and
  their prerequisites up to 2 levels. The source is "attribution".
- `correct == 1`: bottleneck is the lowest-mastery candidate.

Clarifications adopted in the mock and the contract test (change them here
first if the team disagrees):

- "Candidates" means `concept_id`, the `required_concept_ids`, and the
  prerequisites of those up to 2 levels.
- Bottleneck ties go to `concept_id`, then the required concepts, then the
  prerequisites.
- The mock's `model` is the rule-based update replayed over the history from
  0.50: right gives `m += 0.1 * (1 - m)`, wrong gives `m -= 0.1 * m`. The mock
  reports "lowest_mastery" even after a wrong answer; the real engine reports
  "attribution" there.
- The legacy `MockMasteryEngine` adapter (old `(mastery, interaction)` signature) is
  deleted: the backend now calls `update_and_diagnose(history, new_interaction)`.
- Every engine also exposes `model_mastery(history) -> list[float]`: its own
  mastery (15 floats, unrounded, before the cold-start blend) after a verified,
  `steps_since_last`-filled history. The contract test uses it to check the blend.

## Q-Matrix

The single source of truth is Member 3's `data/q_matrix.json` at the repo root.
Resolution order: the constructor argument, then the env var `SHIKSHA_QMATRIX`,
then the repo-root `data/q_matrix.json`. There is no bundled fallback: a missing
file is an error. The old placeholder lives only as a test fixture
(`tests/fixtures/q_matrix_placeholder.json`).

How the file is read:

- The loader requires exactly 15 concepts with ids 0-14, names that match the
  table above, prerequisite ids that exist, no self-loops and no cycles. Extra
  fields (`chapter`, `socratic_guiding_question`, `seed_problems`, ...) are ignored.
- Listed edges are direct dependencies, as Member 3 wrote them. They are not
  required to be a transitive reduction: an edge that is also implied through
  another listed prerequisite (v1 has 0->2, 0->4, 5->7, 6->8, 7->9 and 10->14) is
  kept, and the loader emits a `QMatrixWarning` listing such edges (not an error).
- Depth is the shortest path along the listed edges, so a listed edge is level 1
  even when a longer path exists.
- Candidates are all prerequisites within shortest-path depth 2 of the asked
  concept and of the required concepts (`QMatrix.candidate_ids`).
- A model is only valid for the Q-Matrix it was trained on. `artifacts/config.json`
  records its SHA-256; the engine refuses to load on a different one (see
  "Engine and simulator").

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

## Synthetic data

`glasskt.synth` generates 1,000 prerequisite-aware simulated students
(`python -m glasskt.synth --n 1000 --seed 42 [--qmatrix PATH]`, or `make synth`).
The Q-Matrix path follows the rule above. Output: `data/synth_15c.csv`
(not committed), `data/folds.json` (committed: 5 student-level folds stratified
by group, seed 42) and `results/synth_sanity/` (committed PNGs and
`summary.json`).

- Latent mastery per concept: Beta(2,5) for half the students ("low"), Beta(5,2)
  for the other half ("high").
- Effective mastery of `c` is
  `min(true[c], min over prerequisites p up to depth 2 of true[p] + offset)`,
  with `offset = 0.0` (`SynthConfig.prereq_offset`). One function,
  `effective_mastery`, computes it; P(correct), the curriculum gate and the
  bottleneck label all use it. P(correct) is
  `0.1 + 0.8 * sigmoid(6 * (min effective mastery over the required concepts - 0.5) - difficulty)`.
- Causal bottleneck label (`true_bottleneck`, -1 unless the answer was wrong),
  from the state at answer time: the binding required concept `r*` is the
  required concept with the lowest effective mastery (ties go to the earlier
  one, so the asked concept first). The label is `r*` itself if its own true
  mastery is the binding term, otherwise the prerequisite whose
  `true[p] + offset` is binding. Ties go to the deeper prerequisite: a
  prerequisite beats the concept itself, a deeper level (shortest path from the
  concept) beats a shallower one, and the lower id wins at equal depth.
- Curriculum: three chapter tracks (concepts 0-4, 5-9, 10-14, each in order).
  With probability 0.7 a step picks a chapter uniformly and asks that chapter's
  current concept; otherwise (0.3) it is a random review concept. A chapter
  moves to its next concept when the current concept's effective mastery is at
  least 0.7 or after 12 verified attempts on it (any step on that concept
  counts). The last concept of a chapter stays current.
- `correct == -1` rows (10%) do not change latent state or the attempt counts
  and are not training targets.
- `steps_since_last` in the CSV follows the engine's derivation rule exactly.
- `results/synth_sanity/summary.json` reports rows per concept (count and
  percent), the share of wrong answers whose true bottleneck is not the asked
  concept (overall, per group, per chapter) and an `acceptance` block. The
  acceptance bar is every concept at least 3% of rows and an overall share of at
  least 15%. If it fails, report the numbers; do not tune parameters to pass.
- That share depends on the Q-Matrix. After any change to `data/q_matrix.json`,
  re-run `make synth` and read `summary.json`.

## Model and training

`glasskt.model.GlassKT` (PyTorch, `num_concepts` parameter) and `glasskt.train`
(`python -m glasskt.train --fold 0`, or `make train`; `make train-free` for the
ablation). Needs the `[train]` extra.

- Inputs per verified step: required-concept multi-hot `q`, logged difficulty
  `d`, response `correct` (0/1) and `steps_since_last` as `floor(log2(1 + gap))`
  capped at 7 (8 buckets). Rows with `correct == -1` are dropped from sequences.
- Question embedding (Rasch style): `e_q = (q @ E) / sum(q) + d * (q @ D) / sum(q)`.
  Interaction embedding = `e_q` + response embedding + steps-bucket embedding.
- Encoder: 2 layers, 4 heads, hidden 64, dropout 0.2, pre-norm with residuals,
  causal self-attention. A learned decay `-softplus(theta_h) * distance` is added
  to the attention logits before the softmax, `theta` per head per layer,
  initialised so `softplus(theta) = theta_init` (default 0.1).
- Mastery head: `m_t = sigmoid(Linear(hidden -> num_concepts)(h_t))`, the state
  after step t.
- Structured prediction for the next item `(q', d')`: weighted softmin
  `s = -tau * log(sum_c q'_c exp(-m_c / tau) / sum_c q'_c)` with `tau = 0.1`, then
  `P = sigmoid(logit(clamp(s, 1e-4, 1 - 1e-4)) - beta * d')`, `beta` learned
  (init 1.0). `q'` is a float tensor so gradients w.r.t. every entry, including
  zeros, are defined (the engine does not use them; the derivation of the margin rule below is
  checked against them in `tests/test_engine.py`).
- Optional `--recency` (model flag `recency`, default off; the committed weights do not use it):
  `m_c = sigmoid(W h + a_c * log1p(gap_c) + b_c)` with `a_c`, `b_c` learned per concept (zeros at the
  start) and `gap_c` the steps since concept `c` was last practised within the sequence or window
  (0 if practised at this step; capped at 500; never practised = 500). The model computes the gaps
  from the required-concept multi-hot, so the engine needs no extra input: it loads such weights from
  `config.json` (`model.recency`) and derives the gaps from the history it is given.
- Ablation `--head free`: `P = sigmoid(Linear([h_t, e_q']))`. Its mastery output
  gets no training signal, so mastery validity is only reported for the
  structured head.
- Training data: `data/synth_15c.csv` with `data/folds.json`. Windows of at most
  50 steps, stride 25 (a window that adds nothing beyond the previous one is
  skipped). Target is the next verified step's correctness. Fold k is the test
  fold, fold `(k + 1) % 5` is the validation fold, the other three train.
- Training reads only the logged columns (`difficulty_logged`), never
  `difficulty_true`, `true_mastery` or `true_bottleneck`. `true_mastery` is read
  afterwards, by evaluation code only.
- Loss: BCE on the next-step prediction. Adam lr 1e-3, batch 64, at most 50
  epochs, early stopping on validation AUC (patience 5), seed 42. CPU, or CUDA if
  available.
- Evaluation scores each test target once (from the first window that covers
  it). Outputs: `results/glasskt_train.csv` (auc, acc, f1, rmse, ece, the learned
  decay per layer and head, beta, training time),
  `results/glasskt_mastery_validity.csv` (Spearman and Pearson between predicted
  and true mastery, pooled and per concept, plus the ECE of the next-step
  predictions), `artifacts/glasskt_weights.pt` and `artifacts/config.json`
  (hyperparameters, `num_concepts`, Q-Matrix SHA-256, git SHA and whether the tree
  was dirty, learned decay and beta).
## Engine and simulator

`glasskt.inference.GlassKTEngine` (`src/glasskt/inference.py`; the backend imports it as
`ml.glasskt.inference.GlassKTEngine`) wraps the trained structured-head model behind the API above.

- Weights and `config.json` are loaded once in `__init__` (CPU, eval mode,
  `torch.set_num_threads(1)`). Default weights: `artifacts/glasskt_weights.pt`. Only the
  structured head is accepted. The engine hashes the Q-Matrix it loads and compares it with
  `qmatrix_sha256` in `config.json`: a different hash raises `QMatrixMismatchError`, unless the env
  var `GLASSKT_ALLOW_QMATRIX_MISMATCH=1` is set, which logs a warning and runs anyway
  (`qmatrix_matches_training` is then False). Retrain with `make synth train` after any
  Q-Matrix change.
- Each call runs one forward pass over the verified history (at most 50 steps). `mastery_vector`
  is `0.5 * (1 - w) + m * w` with `m` the mastery head after the last verified step.
- `correct == 0`, the evidence-gated margin rule. `asked` is `concept_id`; candidates come from
  `QMatrix.candidate_ids`; `m` is the returned (blended) mastery; `evidence` is `concept_evidence`.
  A prerequisite candidate `p` (any candidate other than `asked`) is blamed only if
  `evidence[p] >= min_attempts` AND `m_p < m_asked - delta`. Among the qualifying `p` the lowest
  `m_p` wins (ties go to candidate order); if none qualifies, or prerequisite blame is disabled,
  the bottleneck is `asked`. The source stays "attribution".
  `bottleneck_scores = {str(c): m_asked - m_c}` for every candidate (so `asked` scores 0 and a
  weaker candidate scores above 0, whether or not the gate lets it be blamed).
  `config.json` carries `attribution.prereq_blame_enabled`, `attribution.delta` and
  `attribution.min_attempts` (defaults when absent: enabled, 0.0, 2). They are chosen on the
  validation fold by `eval/bottleneck_recovery.py` (`make recovery`): grid delta in
  {0, 0.05, 0.1, 0.15, 0.2, 0.3} x min_attempts in {1, 2, 3}, the setting with the highest
  prerequisite recall subject to prerequisite precision >= 0.6, and if none qualifies
  `prereq_blame_enabled` is false (always the asked concept). With `min_attempts = 0` the rule is
  the plain margin rule derived below.
- Derivation. Under the softmin head, with required set `R` (`q'_r = 1` on `R`), `D = |R|` and
  `s = -tau * log(sum_R exp(-m_r / tau) / D)`, the derivative at an entry `c` outside `R`
  (a zero entry) is `ds/dq'_c = (tau / D) * (1 - exp((s - m_c) / tau))`. It is monotone increasing
  in `m_c`, negative exactly when `m_c < s`, and its size grows with the gap `s - m_c`. The logit
  `log(s) - log(1 - s) - beta * d'` is an increasing function of `s`, so `d logit / dq'_c` has the
  same sign and the same ordering over `c`. At a lone required entry (`R = {a}`) the term is
  scale-free, `s = m_a` and `d logit / dq'_a = 0`. So ranking the candidates by the gradient
  magnitude is ranking them by how far they sit below the asked concept, and for a one-concept
  item the margin rule `m_asked - m_c` is its exact closed form. For several required concepts the
  rule measures the gap to the asked concept, not to `s`; that is a deliberate simplification.
  `tests/test_engine.py` checks the sign, ordering and zero-at-lone-entry claims against autograd.
  The gradient code path is not in the engine.
- `correct == 1`, `-1` and the cold start follow the behaviour rules above. All use `_diagnose`.
- Latency: `python eval/benchmark.py` (`make bench`) reports P50/P95/P99 for the forward-only and
  attribution paths on a 50-step history. Target: P95 under 10 ms.
- Diagnostics (`make diag`, `eval/attribution_diag.py`, `results/attribution_diag_fold0.md`) explain
  the recovery numbers below. They do not change a default: `train` has `--max_len` and `--stride`
  (defaults 50 and 25) and the engine has an optional `window` argument (default 50, the contract),
  both used only to test a model trained and read with 200 steps.
- Recency diagnostics (`make recency`, `eval/recency_diag.py`, `results/recency_diag.md`): a recency
  heuristic, a fair student-mean baseline (the student's own smoothed accuracy), a forgetting ablation
  (`synth --no-forgetting`, default unchanged: latent mastery decays by 0.995 per step when a concept is
  not practised) and the `--recency` head. Models it trains go to `results/tmp/` and are not committed.
- Recovery (`results/bottleneck_recovery_fold0.csv`, test fold, wrong answers scored against the
  generator's `true_bottleneck`). About 82% of wrong answers truly blame the asked concept, so
  "always asked" has the best top-1 accuracy but never names a prerequisite. The plain margin rule
  (delta 0, no gate) finds the exact prerequisite in about 28% of the prerequisite cases, below a
  random candidate (about 34%). Validation selected delta 0.1 and min_attempts 2 for the gated rule,
  the only region where prerequisite precision reaches 0.6: on the test fold it blames a prerequisite
  on about 6% of the true-prerequisite cases, with class-level precision about 0.65 and exact-prerequisite
  accuracy about 2%. At this model quality, which prerequisite is to blame is not reliably
  recoverable. Read a non-asked bottleneck as a hint.
- Why (`results/attribution_diag_fold0.md`, `results/sample_complexity_fold0.md`,
  `results/mastery_calibration_fold0.md`): the mastery estimate has almost no per-concept resolution
  within a student, and the sweep over sequence length (`make sweep`) shows how recovery moves with
  data per concept.

`glasskt.synth.SimStudent(seed, group=None, qmatrix=None)` is a steppable simulated student for RL
environments: `reset()`, `step(concept_id, required_concept_ids, difficulty) -> 0/1`,
`true_mastery()` (evaluation only), `effective_mastery()` and `true_bottleneck(required)`. It uses
the same `required_state`, `p_correct_fn` and `apply_outcome` as the batch generator (a test replays
batch students through it). It has no curriculum: the caller picks every concept. Same seed and same
steps give the same outcomes.

## Data and seeds

- Seeds: 42.
- Raw data in `data/raw` is gitignored.
- Weights in `artifacts/` are committed.

## Docs style

Never use em dashes in docs.

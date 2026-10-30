# Attribution diagnostics, test fold 0

Q-Matrix `51e64b2dec07`, 200 students, 4880 wrong answers, of which 4770 have a known latent state before the answer and are the events below (110 first-ever answers left out). Rule: margin, delta 0.0. Default model: window 50, `artifacts/glasskt_weights.pt`.
Of the 4770 events, 3893 truly blame the asked concept and 877 blame a prerequisite or another required concept.

## 1. Within-student ranking

Spearman between the engine's mastery vector and the true mastery after the step, across the 15 concepts, computed per step, averaged within each student, then summarised over students. The pooled number ranks all (step, concept) pairs together, so it also rewards telling students apart.

| rows | n steps | n students | student mean | student median | step mean | pooled | undefined |
|---|---|---|---|---|---|---|---|
| wrong-answer events | 4770 | 200 | 0.1745 | 0.1790 | 0.2300 | 0.6991 | 0 |
| every verified step | 9561 | 200 | 0.1705 | 0.1684 | 0.1870 | 0.7083 | 0 |

## 2. Recovery by stratum (margin rule, delta 0)

`margin exact` is the share of true-prerequisite events where the rule names exactly the true prerequisite; `random exact` is the expectation for a uniformly random candidate (1 / number of candidates). Recall is the share of true-prerequisite events where the rule blames something other than the asked concept.

### (a) window (true-prerequisite events only)

| stratum | events | true-prereq events | margin exact | random exact | margin recall | random recall |
|---|---|---|---|---|---|---|
| true bottleneck in the last-50 window | 627 | 627 | 0.2616 | 0.3533 | 0.5024 | 0.6467 |
| not in the window, seen earlier | 7 | 7 | 0.0000 | 0.2190 | 0.1429 | 0.7810 |
| not in the window, never seen | 243 | 243 | 0.3416 | 0.3024 | 0.5967 | 0.6976 |

### (b) group

| stratum | events | true-prereq events | margin exact | random exact | margin recall | random recall |
|---|---|---|---|---|---|---|
| low | 3013 | 363 | 0.2176 | 0.3384 | 0.3857 | 0.6616 |
| high | 1757 | 514 | 0.3268 | 0.3379 | 0.6245 | 0.6621 |

### (c) number of candidates

| stratum | events | true-prereq events | margin exact | random exact | margin recall | random recall |
|---|---|---|---|---|---|---|
| 1 candidate | 2081 | 0 | n/a | n/a | n/a | n/a |
| 2 candidates | 1315 | 185 | 0.2324 | 0.5000 | 0.2324 | 0.5000 |
| 3+ candidates | 1374 | 692 | 0.2948 | 0.2948 | 0.6040 | 0.7052 |

### (d) chapter of the asked concept

| stratum | events | true-prereq events | margin exact | random exact | margin recall | random recall |
|---|---|---|---|---|---|---|
| Quadratic (0-4) | 1646 | 258 | 0.3488 | 0.3734 | 0.5271 | 0.6266 |
| Arithmetic progression (5-9) | 1513 | 323 | 0.2539 | 0.2684 | 0.5604 | 0.7316 |
| Coordinate geometry (10-14) | 1611 | 296 | 0.2534 | 0.3834 | 0.4865 | 0.6166 |

## 3. Noise floor

True mastery before the answer plus N(0, sigma) on every concept, through the same rule (20 seeded draws per sigma). Sigma 0 is the best the margin rule can do with perfect mastery. Sigmas above 0.2 are extra, to place the model.

| sigma | exact prereq | balanced acc | prereq recall | top-1 |
|---|---|---|---|---|
| 0.00 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 0.02 | 0.9030 | 0.9671 | 0.9478 | 0.9711 |
| 0.05 | 0.7812 | 0.9235 | 0.8837 | 0.9298 |
| 0.10 | 0.6529 | 0.8694 | 0.8156 | 0.8736 |
| 0.15 | 0.5753 | 0.8304 | 0.7727 | 0.8306 |
| 0.20 | 0.5257 | 0.8070 | 0.7520 | 0.8001 |
| 0.30 (extra) | 0.4724 | 0.7716 | 0.7162 | 0.7617 |
| 0.40 (extra) | 0.4411 | 0.7550 | 0.7037 | 0.7391 |
| our model | 0.2816 | 0.6904 | 0.5257 | 0.7497 |

RMSE between our predicted mastery and the true mastery: 0.1669 against the state after the step (the same moment), 0.1683 against the state before the answer (the one the noise rows perturb). By RMSE alone the model sits at sigma = 0.168, but the rule needs differences between concepts: its exact-prerequisite accuracy is below the whole curve (worse than sigma 0.40) and its balanced accuracy is below the whole curve (worse than sigma 0.40).
For scale, a predictor that knew only each student's average true mastery (the same number for all 15 concepts) would have RMSE 0.1452, which is the within-student spread of true mastery.

## 4. Alternative estimators, same margin rule, full history

Laplace: per concept, (right + 1) / (attempts + 2), crediting every required concept of a step. BKT: per concept, p_init 0.3, p_learn 0.1, p_slip 0.1, p_guess 0.2, updated on every required concept. Both read the student's whole history (no 50-step window) and include the current wrong answer. Their RMSE is only a rough guide: they are on a different scale from latent mastery.

| estimator | top-1 | balanced acc | prereq recall | prereq precision | exact prereq | within-student Spearman | RMSE |
|---|---|---|---|---|---|---|---|
| GlassKT, window 50 (default) | 0.7497 | 0.6904 | 0.5257 | 0.4498 | 0.2816 | 0.1745 | 0.1669 |
| Laplace accuracy, full history | 0.7553 | 0.6375 | 0.3877 | 0.4365 | 0.1699 | 0.0912 | 0.2336 |
| BKT, full history | 0.7537 | 0.6600 | 0.4413 | 0.4505 | 0.1984 | 0.1421 | 0.2780 |
| always asked | 0.8161 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | n/a | n/a |
| lowest mastery (GlassKT) | 0.7497 | 0.6904 | 0.5257 | 0.4498 | 0.2816 | n/a | n/a |
| oracle: true mastery, sigma 0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |

## 5. Window variant (trained and read with a 200-step window)

Same seed, data and folds; only `max_len` (and the engine `window`) changes. The default is unchanged. AUC is on all next-step targets of the test fold, the other columns on the wrong-answer events.

| model | test AUC | within-student Spearman | pooled Spearman | top-1 | balanced acc | prereq recall | prereq precision | exact prereq |
|---|---|---|---|---|---|---|---|---|
| window 50 (default) | 0.6709 | 0.1745 | 0.6991 | 0.7497 | 0.6904 | 0.5257 | 0.4498 | 0.2816 |
| window 200 (variant) | 0.6717 | 0.1728 | 0.7042 | 0.7537 | 0.6978 | 0.5359 | 0.4626 | 0.2828 |

## Conclusion

1. The dominant cause is that the mastery estimate carries almost no per-concept information within a student: within-student Spearman is 0.17 (pooled 0.70, which is mostly between-student level), and the model's RMSE 0.167 is worse than predicting each student's average level (0.145).
2. It is not the rule: the same margin rule on true mastery scores 1.00 exact-prerequisite and still 0.78 at sigma 0.05, while the model (0.28) sits below even sigma 0.4 (0.44), so its error is a lack of per-concept resolution, not small independent noise.
3. It is not the window: training and reading with 200 steps changes nothing material (AUC 0.6709 to 0.6717, within-student Spearman 0.175 to 0.173, exact prerequisite 0.282 to 0.283).
4. It is not a better simple estimator: full-history Laplace (0.17) and BKT (0.20) are worse than GlassKT (0.28), and all three are below a random candidate (0.34) on exact prerequisite.
5. The evidence is thin: 28% of true-prerequisite events (243 of 877) blame a prerequisite the student has never attempted, and a student has about 48 verified steps over 15 concepts, so per-concept identifiability, not delta or window, is the limit to fix.


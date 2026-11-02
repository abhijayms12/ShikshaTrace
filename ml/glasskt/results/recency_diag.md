# Recency diagnostics, test fold 0

Two datasets: L=50 is the default data (30 to 80 rows per student, window 50, the committed weights); L=200 is the sweep data (200 rows per student, window 200, `max_len` 200). The recency head and the forgetting-free baseline are trained here (results/tmp, not committed). Events are wrong answers with a known latent state before the answer. The recency heuristic blames the candidate with the most verified steps since it was last required (never practised = infinity; the gap is measured before the current attempt; ties go to the deeper prerequisite, then the lower id).

## 1. Recency heuristic against the model's rules

### L=50 (4770 events)

| rule | top-1 | exact prereq | balanced acc | prereq precision | prereq recall |
|---|---|---|---|---|---|
| recency heuristic | 0.6541 | 0.4709 | 0.7422 | 0.3685 | 0.7891 |
| margin, delta 0 (GlassKT) | 0.7497 | 0.2816 | 0.6904 | 0.4498 | 0.5257 |
| gated (delta 0.1, min attempts 2; selected on validation) (GlassKT) | 0.8143 | 0.0217 | 0.5266 | 0.6543 | 0.0604 |
| always asked | 0.8161 | 0.0000 | 0.5000 | 0.0000 | 0.0000 |
| random candidate | 0.6612 | 0.3390 | 0.6973 | 0.3586 | 0.6607 |

### L=200 (18832 events)

| rule | top-1 | exact prereq | balanced acc | prereq precision | prereq recall |
|---|---|---|---|---|---|
| recency heuristic | 0.4906 | 0.5798 | 0.6695 | 0.4108 | 0.8868 |
| margin, delta 0 (GlassKT) | 0.6915 | 0.2787 | 0.7110 | 0.6454 | 0.5527 |
| gated (delta 0, min attempts 1; selected on validation) (GlassKT) | 0.6947 | 0.2611 | 0.7076 | 0.6598 | 0.5338 |
| always asked | 0.6990 | 0.0000 | 0.5000 | 0.0000 | 0.0000 |
| random candidate | 0.4733 | 0.3203 | 0.6093 | 0.3883 | 0.6794 |

## 2. Fair student-mean baseline

RMSE against the true mastery after the step. `fair student mean` predicts, for every concept, the student's own Laplace-smoothed verified accuracy so far (the same number for all concepts, no oracle). `oracle student mean` knows each student's average true mastery. `constant 0.5` is the cold-start prior.

| data | model | model RMSE | fair student mean | oracle student mean | constant 0.5 | beats the fair mean |
|---|---|---|---|---|---|---|
| L=50 | GlassKT | 0.1669 | 0.1977 | 0.1445 | 0.2380 | yes |
| L=50 | GlassKT with recency head | 0.1675 | 0.1977 | 0.1445 | 0.2380 | yes |
| L=200 | GlassKT | 0.1274 | 0.1619 | 0.1401 | 0.1924 | yes |
| L=200 | GlassKT with recency head | 0.1299 | 0.1619 | 0.1401 | 0.1924 | yes |

## 3. Forgetting ablation (L=200)

The same L=200 data regenerated with forgetting off (`synth --no-forgetting`: latent mastery does not decay when a concept is not practised), GlassKT retrained with `max_len` 200. Within-student Spearman is against the true mastery after the step; for the recency heuristic the ranking score is -log1p(gap). Random exact is the expectation for a random candidate.

| forgetting | estimator | events | within-student Spearman | exact prereq | random exact | balanced acc | GlassKT test AUC |
|---|---|---|---|---|---|---|---|
| forgetting on (default) | GlassKT | 18832 | 0.4267 | 0.2787 | 0.3203 | 0.7110 | 0.6618 |
| forgetting on (default) | BKT | 18832 | 0.3594 | 0.3292 | 0.3203 | 0.7014 | n/a |
| forgetting on (default) | recency heuristic | 18832 | 0.4049 | 0.5798 | 0.3203 | 0.6695 | n/a |
| forgetting off | GlassKT | 14296 | 0.4045 | 0.3216 | 0.3069 | 0.7817 | 0.7040 |
| forgetting off | BKT | 14296 | 0.3495 | 0.3363 | 0.3069 | 0.7565 | n/a |
| forgetting off | recency heuristic | 14296 | 0.2232 | 0.4252 | 0.3069 | 0.6504 | n/a |

## 4. Recency-aware mastery head

`m_c = sigmoid(W h + a_c log1p(gap_c) + b_c)`, a_c and b_c learned per concept (zeros at the start), gap_c = steps since concept c was last practised within the window (cap 500; never = 500), computed by the model from the history. Model flag `--recency`, default off. Trained with forgetting on at both lengths; the baseline is the existing model of that dataset.

### L=50: model quality

| model | test AUC | within-student Spearman | mastery RMSE | fair student-mean RMSE | oracle student-mean RMSE |
|---|---|---|---|---|---|
| GlassKT (current) | 0.6709 | 0.1745 | 0.1669 | 0.1977 | 0.1445 |
| GlassKT + recency head | 0.6719 | 0.1866 | 0.1675 | 0.1977 | 0.1445 |

### L=50: recovery

| rule | top-1 | exact prereq | balanced acc | prereq precision | prereq recall |
|---|---|---|---|---|---|
| recency head, margin delta 0 | 0.7405 | 0.3227 | 0.7234 | 0.4547 | 0.6123 |
| gated (delta 0.1, min attempts 2; selected on validation) (recency head) | 0.8136 | 0.0319 | 0.5336 | 0.6296 | 0.0775 |
| current model, margin delta 0 | 0.7497 | 0.2816 | 0.6904 | 0.4498 | 0.5257 |
| gated (delta 0.1, min attempts 2; selected on validation) (current model) | 0.8143 | 0.0217 | 0.5266 | 0.6543 | 0.0604 |
| recency heuristic | 0.6541 | 0.4709 | 0.7422 | 0.3685 | 0.7891 |
| random candidate | 0.6612 | 0.3390 | 0.6973 | 0.3586 | 0.6607 |

### L=200: model quality

| model | test AUC | within-student Spearman | mastery RMSE | fair student-mean RMSE | oracle student-mean RMSE |
|---|---|---|---|---|---|
| GlassKT (current) | 0.6618 | 0.4267 | 0.1274 | 0.1619 | 0.1401 |
| GlassKT + recency head | 0.6620 | 0.4604 | 0.1299 | 0.1619 | 0.1401 |

### L=200: recovery

| rule | top-1 | exact prereq | balanced acc | prereq precision | prereq recall |
|---|---|---|---|---|---|
| recency head, margin delta 0 | 0.6967 | 0.2949 | 0.7292 | 0.6605 | 0.5886 |
| gated (delta 0, min attempts 1; selected on validation) (recency head) | 0.6994 | 0.2711 | 0.7225 | 0.6754 | 0.5611 |
| current model, margin delta 0 | 0.6915 | 0.2787 | 0.7110 | 0.6454 | 0.5527 |
| gated (delta 0, min attempts 1; selected on validation) (current model) | 0.6947 | 0.2611 | 0.7076 | 0.6598 | 0.5338 |
| recency heuristic | 0.4906 | 0.5798 | 0.6695 | 0.4108 | 0.8868 |
| random candidate | 0.4733 | 0.3203 | 0.6093 | 0.3883 | 0.6794 |

## Conclusion

(a) Forgetting explains only part of it: with forgetting off GlassKT moves from 0.279 to 0.322 exact-prerequisite (random 0.320 and 0.307) and BKT barely changes (0.329 to 0.336), so the flat GlassKT curve is not mainly forgetting, although the recency heuristic's lead over random shrinks from 0.26 to 0.12 (0.580 to 0.425), so a bit over half of that lead comes from forgetting and the rest from never-practised concepts being unlearned.
(b) No: the recency head lifts exact-prerequisite from 0.282 to 0.323 at L=50 and from 0.279 to 0.295 at L=200, but stays below random (0.339 and 0.320); only the plain recency heuristic beats random (0.471 and 0.580, against GlassKT 0.282 and 0.279), at low precision (0.37 and 0.41) because it almost always blames a prerequisite.
(c) Against the fair student-mean RMSE yes (0.168 against 0.198 at L=50, 0.130 against 0.162 at L=200), but the current model does too (0.167 and 0.127), so the head adds nothing on RMSE (slightly worse by 0.0006 and 0.0025), and it beats the oracle student mean only at L=200 (0.130 against 0.140).
(d) Recommendation: freeze the current model and do not adopt the recency head as default (AUC +0.001 and +0.0002, no RMSE gain, exact-prerequisite still below random); consider the recency heuristic as the prerequisite-blame signal instead, but only after checking it on non-synthetic data because half of its edge here depends on the simulator's forgetting.


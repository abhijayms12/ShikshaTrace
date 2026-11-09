# GlassKT hyperparameter sensitivity (synthetic, 5 folds)

One setting changed at a time from the default (lr 1e-3, hidden 64, dropout 0.2, decay init 0.1); the full grid is skipped.
Batch 64, patience 5, max_epochs 50 and seed 42 are fixed. Test fold k, validation fold (k + 1) % 5. The default row
reproduces the synthetic GlassKT rows of results/baselines.csv. Decay init is the starting value of softplus(theta) in the
attention decay; the handbook gives no values, so 0.01 (almost no recency bias) and 1.0 (strong) bracket the default 0.1.

| setting | value | AUC (mean +- std) | delta AUC vs default (paired std) | best epoch | epochs run (max) | cap hits |
|---|---|---|---|---|---|---|
| default | default | 0.6640 +- 0.0066 | - | 6.2 | 11.2 (12) | 0/5 |
| lr | 0.0001 | 0.6640 +- 0.0062 | +0.0000 (0.0015) | 28.0 | 33.0 (39) | 0/5 |
| lr | 1e-05 | 0.6465 +- 0.0063 | -0.0175 (0.0024) | 50.0 | 50.0 (50) | 5/5 |
| hidden | 128 | 0.6612 +- 0.0075 | -0.0028 (0.0039) | 5.8 | 10.8 (12) | 0/5 |
| hidden | 256 | 0.6580 +- 0.0070 | -0.0059 (0.0034) | 4.8 | 9.8 (10) | 0/5 |
| dropout | 0.5 | 0.6664 +- 0.0058 | +0.0024 (0.0013) | 13.4 | 18.4 (23) | 0/5 |
| theta_init | 0.01 | 0.6641 +- 0.0063 | +0.0001 (0.0009) | 5.4 | 10.4 (12) | 0/5 |
| theta_init | 1 | 0.6434 +- 0.0064 | -0.0205 (0.0037) | 9.2 | 14.2 (16) | 0/5 |

## Reading

Each line is the mean over folds of (variant AUC minus default AUC on the same test fold), so fold difficulty cancels.
A change counts as clear only when the paired mean is more than 2 standard errors from zero and larger than 0.005 AUC;
with 5 folds and one seed this is a screen, not a significance test.

- Learning rate: 0.0001: +0.0000 AUC (no clear change); 1e-05: -0.0175 AUC (worse, cap hit in 5 of 5 folds).
- Hidden size: 128: -0.0028 AUC (no clear change); 256: -0.0059 AUC (worse).
- Dropout: 0.5: +0.0024 AUC (no clear change).
- Decay initialisation: 0.01: +0.0001 AUC (no clear change); 1: -0.0205 AUC (worse).

Largest swing by setting (max |delta AUC|): Decay initialisation 0.0205, Learning rate 0.0175, Hidden size 0.0059, Dropout 0.0024.

Cap caveat: lr=1e-05 reached the 50-epoch cap in at least one fold, so early stopping did not trigger and the model was still improving or had not settled. max_epochs was deliberately not raised. That result says what this lr gives within the fixed budget, and is not evidence that this lr is bad at convergence. The default lr 1e-3 stops long before the cap (see epochs_run).

Figure: figures/hparam_sensitivity.png. Per-run rows: results/hparam_sensitivity.csv.

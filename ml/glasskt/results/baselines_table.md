# Baselines: next-step prediction, concept level

| Model | Synthetic AUC | Synthetic ACC | Synthetic F1 | Synthetic RMSE | ASSIST2009 AUC (no repeat rows) | ASSIST2009 AUC (all targets)† | ASSIST2009 ACC† | ASSIST2009 F1† | ASSIST2009 RMSE† | ASSIST2015 AUC | ASSIST2015 ACC | ASSIST2015 F1 | ASSIST2015 RMSE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BKT | 0.6015 ± 0.0045 | 0.5785 ± 0.0036 | 0.5547 ± 0.0103 | 0.4921 ± 0.0008 | 0.7167 ± 0.0003 | 0.7153 ± 0.0002 | 0.7043 ± 0.0003 | 0.7947 ± 0.0003 | 0.4447 ± 0.0001 | 0.6990 ± 0.0005 | 0.7456 ± 0.0002 | 0.8463 ± 0.0004 | 0.4195 ± 0.0001 |
| DKT | 0.6335 ± 0.0094 | 0.6053 ± 0.0085 | 0.6030 ± 0.0153 | 0.4865 ± 0.0018 | 0.7536 ± 0.0010 | **0.8231 ± 0.0007** | **0.7668 ± 0.0015** | **0.8315 ± 0.0012** | **0.3968 ± 0.0004** | **0.7268 ± 0.0004** | **0.7508 ± 0.0004** | 0.8468 ± 0.0008 | **0.4130 ± 0.0002** |
| DKVMN | 0.6388 ± 0.0052 | 0.6036 ± 0.0043 | 0.5969 ± 0.0135 | 0.4855 ± 0.0013 | 0.7462 ± 0.0006 | 0.8145 ± 0.0007 | 0.7613 ± 0.0008 | 0.8284 ± 0.0014 | 0.4012 ± 0.0005 | 0.7208 | 0.7507 | **0.8471** | 0.4143 |
| SAKT | 0.6356 ± 0.0078 | 0.6022 ± 0.0068 | 0.5880 ± 0.0185 | 0.4861 ± 0.0019 | 0.7280 ± 0.0027 | 0.7520 ± 0.0020 | 0.7215 ± 0.0016 | 0.8040 ± 0.0016 | 0.4324 ± 0.0011 | 0.7084 ± 0.0011 | 0.7466 ± 0.0007 | 0.8453 ± 0.0014 | 0.4181 ± 0.0002 |
| AKT | 0.6385 ± 0.0071 | 0.6011 ± 0.0064 | 0.5994 ± 0.0094 | 0.4851 ± 0.0015 | 0.7456 ± 0.0014 | 0.8155 ± 0.0010 | 0.7622 ± 0.0006 | 0.8300 ± 0.0005 | 0.4013 ± 0.0005 | 0.7208 | 0.7501 | 0.8468 | 0.4143 |
| GlassKT | **0.6640 ± 0.0066** | **0.6189 ± 0.0076** | **0.6152 ± 0.0115** | **0.4805 ± 0.0019** | **0.7562 ± 0.0006** | 0.7548 ± 0.0007 | 0.7234 ± 0.0012 | 0.8005 ± 0.0017 | 0.4309 ± 0.0002 | 0.7263 ± 0.0008 | 0.7505 ± 0.0005 | 0.8466 ± 0.0010 | 0.4134 ± 0.0003 |

Mean ± sample standard deviation over folds; the best mean in each column is bold (highest AUC, ACC, F1; lowest RMSE).
Every model ran with its defaults and nothing was tuned. In each dataset all models score the same targets (pyKT's rows, minus the
repeat rows of a chunk's first question, which a merged-step model cannot predict).

What the models see differs, as their published forms do:

- Synthetic: DKT, SAKT and GlassKT read the required-concept multi-hot; BKT, DKVMN and AKT (one row per step, via pyKT's
  format) read only the asked concept. Only GlassKT reads the logged difficulty and the steps since last practice.
- ASSISTments: GlassKT merges a multi-skill question into one multi-hot step and its prediction stands for each concept
  row. The pyKT models read the expanded rows.
- AKT runs at pyKT's default learning rate, 1e-5, which may leave it undertrained on a dataset this small.

† **All targets include repeat rows, which leak the answer.** pyKT expands a multi-skill question into one row per skill. On a
repeat row the pyKT neural models (DKT, DKVMN, SAKT, AKT) can read the same question's answer from the row before it, so those
rows are easy for them and flatter their all-targets numbers. On ASSIST2009, 9,448 of the 61,716 scored targets (15%) are repeat rows. The primary column, "AUC (no repeat rows)", scores only the
targets none of the models can shortcut, so it is the one to compare. GlassKT merges the expanded rows back into one step and BKT
keeps a separate state per skill, so neither sees a repeat row's answer and their two AUCs barely change.

ASSIST2015 is **incomplete**: folds run: DKVMN 1 of 5, AKT 1 of 5. Its row is a partial result (with one fold there is no std), not a finished comparison.

Only the AUC is also reported without the repeat rows; ACC, F1 and RMSE are over all targets.
See ml/glasskt/README.md. ASSIST2017 was not run (it needs an access approval that was not granted).

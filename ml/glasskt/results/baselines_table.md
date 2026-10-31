# Baselines: next-step prediction, concept level

| Model | Synthetic AUC | Synthetic ACC | Synthetic F1 | Synthetic RMSE |
|---|---|---|---|---|
| BKT | 0.6015 ± 0.0045 | 0.5785 ± 0.0036 | 0.5547 ± 0.0103 | 0.4921 ± 0.0008 |
| DKT | 0.6335 ± 0.0094 | 0.6053 ± 0.0085 | 0.6030 ± 0.0153 | 0.4865 ± 0.0018 |
| DKVMN | 0.6388 ± 0.0052 | 0.6036 ± 0.0043 | 0.5969 ± 0.0135 | 0.4855 ± 0.0013 |
| SAKT | 0.6356 ± 0.0078 | 0.6022 ± 0.0068 | 0.5880 ± 0.0185 | 0.4861 ± 0.0019 |
| AKT | 0.6385 ± 0.0071 | 0.6011 ± 0.0064 | 0.5994 ± 0.0094 | 0.4851 ± 0.0015 |
| GlassKT | **0.6640 ± 0.0066** | **0.6189 ± 0.0076** | **0.6152 ± 0.0115** | **0.4805 ± 0.0019** |

Mean ± sample standard deviation over folds; the best mean in each column is bold (highest AUC, ACC, F1; lowest RMSE).
Every model ran with its defaults and nothing was tuned. In each dataset all models score the same targets.

What the models see differs, as their published forms do:

- Synthetic: DKT, SAKT and GlassKT read the required-concept multi-hot; BKT, DKVMN and AKT (one row per step, via pyKT's
  format) read only the asked concept. Only GlassKT reads the logged difficulty and the steps since last practice.
- ASSISTments: GlassKT merges a multi-skill question into one multi-hot step and its prediction stands for each concept
  row. The pyKT models read the expanded rows, so on a repeat row they can see the same question's answer through the
  row before it, which flatters them. See the second table.
- AKT runs at pyKT's default learning rate, 1e-5, which may leave it undertrained on a dataset this small.

See ml/glasskt/README.md.

# Sample complexity of attribution, test fold 0

1000 synthetic students per length, seed 42, every student with exactly L rows; GlassKT trained on fold 0 with max_len = min(L, 200) and read with the same window, BKT (p_init 0.3, p_learn 0.1, p_slip 0.1, p_guess 0.2) on the full history. Events are wrong answers with a known latent state before the answer; the rule is margin, delta 0, no evidence gate. `RMSE` is predicted vs true mastery after the step; `level RMSE` is the RMSE of predicting each event's own average true mastery for every concept (an oracle student-level predictor). Random exact is the expectation for a random candidate.

## Per length and estimator

| L | estimator | events | responses per concept | within-student Spearman | RMSE | level RMSE | exact prereq | random exact | balanced acc | test AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| 50 | GlassKT | 4456 | 1.7191 | 0.1352 | 0.1672 | 0.1439 | 0.3051 | 0.3401 | 0.7011 | 0.6675 |
| 50 | BKT | 4456 | 1.7191 | 0.1389 | 0.2779 | 0.1439 | 0.2412 | 0.3401 | 0.6678 | n/a |
| 100 | GlassKT | 9031 | 3.5800 | 0.3447 | 0.1480 | 0.1462 | 0.2929 | 0.3389 | 0.6936 | 0.6711 |
| 100 | BKT | 9031 | 3.5800 | 0.2696 | 0.2742 | 0.1462 | 0.2949 | 0.3389 | 0.6948 | n/a |
| 200 | GlassKT | 18832 | 7.5856 | 0.4267 | 0.1274 | 0.1408 | 0.2787 | 0.3203 | 0.7110 | 0.6618 |
| 200 | BKT | 18832 | 7.5856 | 0.3594 | 0.2953 | 0.1408 | 0.3292 | 0.3203 | 0.7014 | n/a |
| 400 | GlassKT | 40316 | 15.7553 | 0.4801 | 0.1498 | 0.1483 | 0.2950 | 0.2977 | 0.7178 | 0.6504 |
| 400 | BKT | 40316 | 15.7553 | 0.2602 | 0.3423 | 0.1483 | 0.3078 | 0.2977 | 0.6918 | n/a |

GlassKT sees the last `window` steps only, so its evidence per concept is lower than the full-history figure when L > 200: L=50: 1.7, L=100: 3.6, L=200: 7.6, L=400: 12.6 responses per concept.

## Noise floor (true mastery + N(0, sigma), exact-prerequisite accuracy)

| L | sigma 0 | sigma 0.05 | sigma 0.1 | sigma 0.15 | sigma 0.2 |
|---|---|---|---|---|---|
| 50 | 1.0000 | 0.8070 | 0.6644 | 0.6102 | 0.5359 |
| 100 | 1.0000 | 0.7589 | 0.6217 | 0.5586 | 0.5030 |
| 200 | 1.0000 | 0.7325 | 0.5966 | 0.5176 | 0.4755 |
| 400 | 0.9999 | 0.7407 | 0.6031 | 0.5298 | 0.4861 |

## Crossings

- GlassKT: never beats random up to 15.8 responses per concept; does not reach 0.6 (max 0.305); the curve is flat or falling at the end, so a straight-line extrapolation is not meaningful.
- BKT: first beats random at L=200 (7.6 responses per concept); does not reach 0.6 (max 0.329); the curve is flat or falling at the end, so a straight-line extrapolation is not meaningful.

![exact-prerequisite accuracy against responses per concept](../figures/sample_complexity.png)

## Conclusion

1. Attribution (exact prerequisite, margin rule) never beats a random candidate for GlassKT up to 15.8 responses per concept (12.6 inside its 200-step window); BKT first does at L=200, 7.6 responses per concept, and only narrowly (0.329 against 0.320, then 0.308 against 0.298 at 15.8).
2. Neither estimator reaches 0.6 exact-prerequisite in the sweep (best 0.329), and the curves are flat, so extrapolating a point is not meaningful; with true mastery plus noise the same rule reaches about 0.6 at a mastery error near sigma 0.1 (0.60 to 0.66 across lengths).
3. More data does sharpen GlassKT's ranking (within-student Spearman 0.14 to 0.48) and at L=200 its RMSE beats the student-mean predictor (0.127 against 0.141), but that does not turn into exact-prerequisite accuracy, so data per concept alone is not the limit; gate prerequisite blame on evidence and read it as a hint.


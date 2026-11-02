# Mastery calibration by evidence, test fold 0

9561 verified steps x 15 concepts = 143415 (step, concept) pairs. Evidence is the engine's `concept_evidence` (verified attempts on the concept in the 50-step history, this step included). RMSE is against the true mastery after the step. `student mean` is an oracle that knows each student's average true mastery; `model mean` is the model's own average level for every concept, so the gap between `model` and `model mean` is what the per-concept signal adds.

## By evidence level, all concepts

| evidence | pairs | mean error (pred - true) | model RMSE | student-mean RMSE | model-mean RMSE | model beats student mean |
|---|---|---|---|---|---|---|
| 0 | 63309 | -0.0495 | 0.1955 | 0.1431 | 0.1872 | no |
| 1 | 31405 | -0.0538 | 0.1622 | 0.1282 | 0.1527 | no |
| 2 | 14213 | -0.0555 | 0.1474 | 0.1187 | 0.1430 | no |
| 3+ | 34488 | -0.0589 | 0.1249 | 0.1526 | 0.1804 | yes |
| 3+ without chapter openers | 15995 | -0.0673 | 0.1307 | 0.1082 | 0.1267 | no |

## By concept and evidence level (model RMSE / student-mean RMSE, pairs)

| concept | evidence 0 | evidence 1 | evidence 2 | evidence 3+ |
|---|---|---|---|---|
| 0 | 0.233 / 0.124 (969) | 0.188 / 0.127 (1083) | 0.148 / 0.130 (957) | 0.121 / 0.182 (6552) |
| 1 | 0.197 / 0.142 (4300) | 0.164 / 0.123 (2272) | 0.154 / 0.121 (946) | 0.148 / 0.128 (2043) |
| 2 | 0.193 / 0.132 (5375) | 0.155 / 0.126 (2319) | 0.133 / 0.113 (849) | 0.119 / 0.105 (1018) |
| 3 | 0.202 / 0.162 (5251) | 0.149 / 0.122 (2412) | 0.137 / 0.108 (787) | 0.117 / 0.090 (1111) |
| 4 | 0.191 / 0.148 (5396) | 0.164 / 0.139 (2426) | 0.189 / 0.125 (830) | 0.150 / 0.117 (909) |
| 5 | 0.235 / 0.117 (1568) | 0.173 / 0.110 (1288) | 0.166 / 0.131 (1051) | 0.121 / 0.191 (5654) |
| 6 | 0.179 / 0.134 (4101) | 0.145 / 0.127 (2239) | 0.155 / 0.124 (1135) | 0.113 / 0.099 (2086) |
| 7 | 0.183 / 0.148 (4605) | 0.168 / 0.134 (2575) | 0.143 / 0.103 (1092) | 0.147 / 0.115 (1289) |
| 8 | 0.195 / 0.152 (4987) | 0.184 / 0.141 (2517) | 0.114 / 0.118 (1117) | 0.107 / 0.096 (940) |
| 9 | 0.203 / 0.147 (5635) | 0.164 / 0.129 (2170) | 0.137 / 0.118 (610) | 0.170 / 0.120 (1146) |
| 10 | 0.228 / 0.127 (1077) | 0.164 / 0.127 (1137) | 0.148 / 0.116 (1060) | 0.117 / 0.175 (6287) |
| 11 | 0.186 / 0.138 (5035) | 0.157 / 0.119 (1846) | 0.155 / 0.117 (744) | 0.136 / 0.116 (1936) |
| 12 | 0.194 / 0.155 (4433) | 0.149 / 0.130 (2308) | 0.130 / 0.103 (1202) | 0.122 / 0.079 (1618) |
| 13 | 0.202 / 0.129 (5339) | 0.160 / 0.124 (2649) | 0.157 / 0.135 (941) | 0.080 / 0.096 (632) |
| 14 | 0.186 / 0.140 (5238) | 0.160 / 0.130 (2164) | 0.137 / 0.114 (892) | 0.111 / 0.116 (1267) |

## Verdict

The model beats the student-mean predictor overall at evidence level(s): 3+.
Excluding the chapter-opening concepts (0, 5, 10), which carry most of the 3+ pairs, at 3+ the model does not beat it (0.131 against 0.108).
By concept and level it wins 6 of 60 cells: concept 0 at 3+, concept 5 at 3+, concept 8 at 2, concept 10 at 3+, concept 13 at 3+, concept 14 at 3+.


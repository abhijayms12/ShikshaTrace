PYTHON ?= python

.PHONY: install test synth train train-free recovery train-w200 diag sweep calibration recency bench hparam faithfulness

install:
	$(PYTHON) -m pip install -e ".[train,eval]" pytest

test:
	$(PYTHON) -m pytest

# 1,000 synthetic students -> data/synth_15c.csv (gitignored), data/folds.json, results/synth_sanity/.
# The Q-Matrix follows CLAUDE.md: set SHIKSHA_QMATRIX, or pass QMATRIX=path.
synth:
	$(PYTHON) -m glasskt.synth --n 1000 --seed 42 --out-dir data --sanity-dir results/synth_sanity $(if $(QMATRIX),--qmatrix $(QMATRIX))

# Fold 0 of data/synth_15c.csv (run `make synth` first): artifacts/glasskt_weights.pt (committed),
# artifacts/config.json, results/glasskt_train.csv, results/glasskt_mastery_validity.csv.
train:
	$(PYTHON) -m glasskt.train --fold 0 --out artifacts/glasskt_weights.pt

# Ablation: free head Linear(hidden + e_q' -> 1). Weights go to results/tmp (not committed); metrics join the same CSV.
train-free:
	$(PYTHON) -m glasskt.train --fold 0 --head free --out results/tmp/free/glasskt_weights.pt

# Chooses the margin rule's delta on the validation fold, evaluates every rule on the test fold,
# writes results/bottleneck_recovery_fold0.csv and saves the chosen delta into artifacts/config.json.
# Run after `make synth train`.
recovery:
	$(PYTHON) eval/bottleneck_recovery.py

# Diagnostics only (the defaults stay window 50): a model trained with max_len 200 into results/tmp/w200
# (not committed), then results/attribution_diag_fold0.md for test fold 0. Needs `make synth train` first.
train-w200:
	$(PYTHON) -m glasskt.train --fold 0 --max_len 200 --out results/tmp/w200/glasskt_weights.pt --results results/tmp/w200

diag: train-w200
	$(PYTHON) eval/attribution_diag.py

# Sample-complexity sweep over sequence length {50, 100, 200, 400} (1,000 students each, about 10 minutes):
# data and weights in results/tmp/sweep (not committed), results/sample_complexity_fold0.{csv,md}, figures/.
sweep:
	$(PYTHON) eval/sample_complexity.py

# Mastery RMSE by evidence level against a student-mean predictor -> results/mastery_calibration_fold0.md.
calibration:
	$(PYTHON) eval/calibration.py

# Recency diagnostics (needs `make synth train sweep`): trains the recency head at L=50 and L=200 and a
# baseline on forgetting-free L=200 data into results/tmp, then writes results/recency_diag.md.
recency:
	$(PYTHON) eval/recency_diag.py

# Handbook items (Member 1 page). Hyperparameter sensitivity: default + 7 one-at-a-time variants x 5 folds on the synthetic
# set (about 6 minutes), resumable -> results/hparam_sensitivity*.{csv,md}, figures/hparam_sensitivity.png. Needs `make synth`.
hparam:
	$(PYTHON) eval/hparam_sensitivity.py run
	$(PYTHON) eval/hparam_sensitivity.py report

# Faithfulness of the bottleneck c* on test fold 0 with the committed weights (needs `make synth`):
# results/faithfulness_fold0.{csv,md}.
faithfulness:
	$(PYTHON) eval/faithfulness.py

# GlassKTEngine latency, 1,000 calls with a 50-step history -> results/engine_latency.json.
# Exits 1 if either path has P95 >= 10 ms.
bench:
	$(PYTHON) eval/benchmark.py

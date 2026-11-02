PYTHON ?= python

.PHONY: install test synth train train-free recovery train-w200 diag bench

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

# GlassKTEngine latency, 1,000 calls with a 50-step history -> results/engine_latency.json.
# Exits 1 if either path has P95 >= 10 ms.
bench:
	$(PYTHON) eval/benchmark.py

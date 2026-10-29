PYTHON ?= python

.PHONY: install test synth train bench

install:
	$(PYTHON) -m pip install -e ".[train,eval]" pytest

test:
	$(PYTHON) -m pytest

# 1,000 synthetic students -> data/synth_15c.csv (gitignored), data/folds.json, results/synth_sanity/.
# The Q-Matrix follows CLAUDE.md: set SHIKSHA_QMATRIX, or pass QMATRIX=path.
synth:
	$(PYTHON) -m glasskt.synth --n 1000 --seed 42 --out-dir data --sanity-dir results/synth_sanity $(if $(QMATRIX),--qmatrix $(QMATRIX))

# Not built yet: these fail loudly so nothing mistakes them for a pass.
train:
	@echo "train: not implemented yet" >&2; exit 1

bench:
	@echo "bench: not implemented yet" >&2; exit 1

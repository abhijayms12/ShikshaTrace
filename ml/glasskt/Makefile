PYTHON ?= python

.PHONY: install test synth train bench

install:
	$(PYTHON) -m pip install -e ".[train,eval]" pytest

test:
	$(PYTHON) -m pytest

# Not built yet: these fail loudly so nothing mistakes them for a pass.
synth:
	@echo "synth: not implemented yet" >&2; exit 1

train:
	@echo "train: not implemented yet" >&2; exit 1

bench:
	@echo "bench: not implemented yet" >&2; exit 1

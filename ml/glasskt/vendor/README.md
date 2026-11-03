# vendor

`pykt_wandb_predict.py` is pyKT's own prediction script, `examples/wandb_predict.py`, copied byte for byte from the
`v0.0.38` tag of https://github.com/pykt-team/pykt-toolkit (the version pinned in `pyproject.toml`).
SHA-256: `4473a2d5260a10e0dba92da911d9cff30b23c7857f9b2cc5145126bd23824105`.
pykt-toolkit is MIT licensed (Copyright (c) 2022 pykt-team).

The pip wheel does not ship the script, so a copy lives here. `glasskt.pykt_adapter.pykt_reference_auc` runs it with
`--use_wandb 0` on every pyKT model's checkpoint and records the AUC it prints as `auc_pykt` in `results/baselines.csv`.
The script is not edited: the adapter builds the `../configs/` files it reads in a temporary directory.

# GlassKT (Member 1)

Knowledge-tracing engine for ShikshaTrace. It turns a student's verified answer
history into a 15-concept mastery vector and names the concept most likely
holding them back.

Status: the trained `GlassKTEngine` implements the full API. `MockGlassKTEngine`
(simple rule-based update, same API) is still there for tests and offline use.

```bash
pip install -e ./ml/glasskt     # from the repo root
cd ml/glasskt && make test
make synth      # 1,000 synthetic students, folds and sanity plots (needs the [eval] extra)
make train      # GlassKT on fold 0 -> artifacts/glasskt_weights.pt, config.json, results/*.csv
make train-free # ablation with the free prediction head
```

- The frozen rules are in [CLAUDE.md](CLAUDE.md). They win over every other doc.
- Integration notes and an example call are in [HANDOFF.md](HANDOFF.md).
- `tests/test_contract.py` is the contract every engine class must pass.
- `GlassKTEngine` (`src/glasskt/inference.py`) is the trained engine; the backend imports it as
  `ml.glasskt.inference.GlassKTEngine`. `make bench` measures its latency (`eval/benchmark.py`); `make diag` runs the attribution diagnostics (`eval/attribution_diag.py`), `make sweep` the sample-complexity sweep (`eval/sample_complexity.py`) and `make calibration` the mastery calibration by evidence (`eval/calibration.py`).
- `glasskt.synth.SimStudent` is a steppable simulated student for RL environments (see HANDOFF.md).
- The Q-Matrix is Member 3's repo-root `data/q_matrix.json` (override with `SHIKSHA_QMATRIX`).
  The old placeholder is only a test fixture.
- `src/glasskt/synth.py` is the synthetic student generator; see the "Synthetic data" section of CLAUDE.md.
- `src/glasskt/model.py` and `src/glasskt/train.py` are the structured-head GlassKT model and its
  training; see the "Model and training" section of CLAUDE.md. `inference.py` wraps them as the engine.
- Member spec: `docs/members/member-1.md`.

## Baselines (the handbook metrics table)

BKT, DKT, DKVMN, SAKT, AKT and GlassKT on a synthetic set and on ASSIST2009 / ASSIST2017: AUC, ACC, F1 and RMSE,
5 folds, concept level. **No model was tuned**: every model runs with its own defaults, and the exact hyperparameters
are recorded per row in `results/baselines.csv` (`hyperparams_json`).

| file | what |
|---|---|
| `results/baselines.csv` | one row per (dataset, model, fold): dataset, model, fold, auc, acc, f1, rmse, params, train_seconds, hyperparams_json |
| `results/baselines_summary.csv` | mean and sample standard deviation (over folds) per dataset and model |
| `results/baselines_table.md` | the paper-ready table, best per column in bold |
| `figures/baselines_auc.png` | grouped bars of AUC with std error bars |

How each model is run:

| model | where it comes from | defaults |
|---|---|---|
| BKT | pyBKT 1.4.3, one standard BKT per concept (prior, learn, slip, guess), fit on the training folds | `Model(seed=42, num_fits=1, parallel=False)`, pyBKT defaults otherwise |
| DKT, SAKT (synthetic) | `src/glasskt/baselines.py`, this repo | DKT: 1-layer GRU, hidden 64, dropout 0.2. SAKT: 1 block, hidden 64, 4 heads, dropout 0.2. Adam lr 1e-3, batch 64, at most 50 epochs, early stopping on validation AUC (patience 5), seed 42 (the same loop as GlassKT) |
| DKVMN, AKT (synthetic), and DKT, DKVMN, SAKT, AKT (ASSISTments) | pykt-toolkit 0.0.38, pyKT's own training loop | pyKT `configs/kt_config.json`: batch 256, Adam, at most 200 epochs, early stopping patience 10 on validation AUC, seed 42. DKT emb 200, dropout 0.1, lr 1e-3. DKVMN dim_s 200, size_m 50, dropout 0.2, lr 1e-3. SAKT emb 256, 8 heads, 1 block, dropout 0.2, lr 1e-3. AKT d_model 256, 1 block, dropout 0.05, d_ff 256, lr 1e-5 |
| GlassKT | `glasskt.model` / `glasskt.train.fit`, this repo | the defaults in `CLAUDE.md` ("Model and training") |

Splits and targets:

- **Synthetic** (`data/synth_15c.csv`, the default 1,000 students, rows 30 to 80 per student): our `data/folds.json`.
  Outer fold k is the test fold, fold (k + 1) % 5 the validation fold, the other three train. DKT, SAKT and GlassKT use
  `train.load_sequences` / `make_windows` (the same windows and next-verified-step targets). For BKT, DKVMN and AKT the CSV is
  converted to pyKT's sequence files by `glasskt.pykt_adapter.write_synth_for_pykt` (pyKT's own `generate_sequences`); a test checks the
  scored targets and labels are identical. pyKT models see the asked concept only (the synthetic data has no question ids, so the
  concept doubles as the question id); our models see the full required-concept multi-hot.
- **ASSISTments**: pyKT's standard preprocessing (data.txt, a fixed 80/20 test split, 5 folds of train/valid, max length 200). For
  fold i the model trains on the other four folds, validates on fold i, and is tested on the shared test set. The GlassKT adapter
  (`pykt_adapter.windows_from_pykt`) reads pyKT's processed sequences: num_concepts is the dataset's skill count, difficulty 0,
  steps_since_last derived inside each chunk, multi-skill rows (`is_repeat`) merged into one multi-hot step, no prerequisites.

Versions used for the synthetic run (Python 3.11.15, macOS arm64, CPU): torch 2.15.0, numpy 1.26.4, pandas 2.2.3,
scikit-learn 1.5.2, pykt-toolkit 0.0.38, pyBKT 1.4.3, matplotlib 3.11.2. Seed 42 everywhere. Install:
`pip install -e "./ml/glasskt[train,baselines]"` (the `baselines` extra pins the versions above; pyBKT 1.4.3 needs numpy 1 and pandas 2).

Run the synthetic set (6 models x 5 folds; DKVMN and especially AKT take a while on CPU because of pyKT's 200-epoch default):

```bash
cd ml/glasskt
make synth                                   # data/synth_15c.csv and data/folds.json, if not there yet
python eval/baselines.py synth               # appends to results/baselines.csv, resumes if interrupted
python eval/baselines.py report              # summary csv, table.md and figures/baselines_auc.png
```

Run ASSISTments on Colab with a T4 (`notebooks/baselines_pykt.ipynb`):

1. In Colab add a secret `GITHUB_TOKEN` (read-only access to this private repo) and enable notebook access; choose Runtime > T4 GPU.
2. Open the notebook from GitHub (branch `m1/baselines`) or upload it, and run the cells in order. The install cell pins the packages above
   (restart the session if Colab asks, then run again from the top).
3. ASSIST2009 downloads automatically. ASSIST2017 needs an access request at
   <https://sites.google.com/view/assistmentsdatamining/dataset>; put `anonymized_full_release_competition_dataset.csv` in Drive at
   `MyDrive/glasskt_baselines/raw/assist2017/` (or paste a Drive file id into `GDRIVE_IDS`). Without it the notebook skips ASSIST2017.
4. Rows are appended to `results/baselines.csv` after every model and mirrored to `MyDrive/glasskt_baselines/`; if Colab disconnects,
   rerun the notebook and it resumes. Raw and processed data live on Drive too.
5. The last cells write the summary, table and figure and download them; commit them over the files in `results/` and `figures/`.

Smoke test (known to run before Colab): `BASELINES_SMOKE=1` runs 2% of ASSIST2009, one fold, one epoch (`results/tmp/`, not committed).

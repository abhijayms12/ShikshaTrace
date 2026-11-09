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

BKT, DKT, DKVMN, SAKT, AKT and GlassKT on a synthetic set and on ASSIST2009 / ASSIST2015: AUC, ACC, F1 and RMSE,
5 folds, concept level. **No model was tuned**: every model runs with its own defaults, and the exact hyperparameters
are recorded per row in `results/baselines.csv` (`hyperparams_json`). **ASSIST2017 was planned and skipped**: it needs an access approval
(request form on the ASSISTments data page) that was not obtained; the script still supports it (`--dataset assist2017`) if the file is ever provided.

| file | what |
|---|---|
| `results/baselines.csv` | one row per (dataset, model, fold): dataset, model, fold, auc, auc_pykt, acc, f1, rmse, params, train_seconds, hyperparams_json. `auc_pykt` is the AUC pyKT's own `wandb_predict.py` prints for the same checkpoint (pyKT models only). `hyperparams_json` also holds the device, the wall time, the scored-target counts, the index ranges every embedding saw and the cross-check numbers |
| `results/baselines_summary.csv` | mean and sample standard deviation (over folds) per dataset and model |
| `results/baselines_table.md` | the paper-ready table, best per column in bold |
| `figures/baselines_auc.png` | grouped bars of AUC with std error bars |

Status (`results/baselines_table.md`): **synthetic, ASSIST2009 and ASSIST2015 are complete** (6 models x 5 folds each); ASSIST2017 was skipped (no access approval).
ASSIST2009 was run partly on the Mac (fold 0: CPU and Apple MPS) and partly on a Colab T4 (folds 1 to 4, CUDA). ASSIST2015 BKT, DKT, SAKT and GlassKT ran on the Mac
and DKVMN and AKT on a Colab T4 (merged with `scripts/merge_colab_results.py`). The metrics do not move with the device (fold-to-fold std at most 0.003 AUC).

ASSIST2009 has 9,448 repeat rows among its 61,716 scored targets (15%): pyKT expands a multi-skill question into one row per skill, and on a
repeat row a pyKT neural model can read the same question's answer from the row before it. **The table therefore leads with the AUC without
repeat rows**; the all-targets columns are secondary and marked with a dagger. Without repeat rows (mean of 5 folds): GlassKT 0.7562, DKT 0.7536,
DKVMN 0.7462, AKT 0.7456, SAKT 0.7280, BKT 0.7167; on all targets DKT leads (0.8231) because DKT, DKVMN and AKT gain about 0.07 AUC from the repeat
rows (SAKT 0.024), while GlassKT and BKT barely move. GlassKT's margin over DKT without repeat rows (0.0026) is small (fold std at most 0.003),
so read it as parity. ASSIST2015 has one concept per row and no question ids, so it has **0 repeat rows** (counted in the train+valid and test files,
`processed.json`), and `auc` equals `auc_pykt` for the pyKT models. No model was tuned. The pyKT cross-check agrees with our scorer to 5e-7 AUC on every pyKT run.

ASSIST2015 fast four on the Mac, 5 folds (mean wall time per run, measured): BKT 271 s (CPU), DKT 101 s, SAKT 210 s, GlassKT 241 s (Apple MPS); 1.14 h for the 20
runs. All 20 scored the same 134,592 targets per fold (98,706 positive), and `auc` equals `auc_pykt` exactly for DKT and SAKT in every fold.

DKVMN and AKT on the Mac CPU, projected from one measured epoch (validation included: DKVMN 201 s, AKT 248 s; epoch counts taken from ASSIST2009
fold 0: about 65 for DKVMN, up to 200 for AKT):

| per fold | time |
|---|---|
| BKT, DKT, SAKT, GlassKT | 0.23 h (measured) |
| DKVMN | about 3.6 h |
| AKT | about 13.8 h |
| total, 5 folds | **about 88 h** |

That is far over the 6 hour budget, so DKVMN and AKT were not run locally. They ran on a Colab T4 (next section) and the rows were merged with the validation script
(same 134,592 targets as the local folds, `auc` equals `auc_pykt` exactly, our scorer within 4e-7 of pyKT's on the same rows). **Measured on the T4 (wall time):**
DKVMN 1,474 s for fold 0 and 382 to 408 s for folds 1 to 4 (0.85 h in total); AKT 3,478 s for fold 0 and 756 to 871 s for folds 1 to 4 (1.88 h in total). Fold 0 was
much slower than the others; the cause was not investigated. All of it is far below the Mac CPU projection above. ASSIST2015 AUC, mean of 5 folds: DKT 0.7268, GlassKT 0.7263, DKVMN 0.7215, AKT 0.7204,
SAKT 0.7084, BKT 0.6990. GlassKT is 0.0005 behind DKT, inside the fold std (0.0004 and 0.0008), so read it as parity; there are no repeat rows on this dataset, so
there is no leakage caveat here.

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
  Every model is scored on the same targets: the rows pyKT scores (every row of a 200-step chunk but its first), minus the repeat
  rows of a chunk's first multi-skill question, which no merged-step model can predict and which a pyKT model could answer from the
  row before it. Predictions are aligned sequence by sequence with the same batch's mask and each sequence is checked against the
  test file (count and labels) before anything is pooled.
- **Checks that fail a run**: (1) data_config.json must cover the data: `num_c` / `num_q` against the largest concept and question
  id over train+valid, test and test-window files (recorded in `data/processed/<dataset>/processed.json`); (2) before every
  embedding lookup of every model, `0 <= index < table size`; (3) pyKT's loaders must hold exactly the rows of their CSVs
  (pyKT's `.pkl` caches are deleted before each run); (4) our scorer on all rows pyKT scores must match pyKT's own
  `wandb_predict.py` AUC within 0.001. The reported `auc` (shared targets) differs from `auc_pykt` by the dropped rows only; the gap
  is stored in `hyperparams_json.pykt_crosscheck`.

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

Run ASSISTments locally (one script, `scripts/run_assist_baselines.py`; the Colab notebook calls the same script):

```bash
cd ml/glasskt
# raw files (gitignored, names as in pyKT's dname2paths):
#   data/raw/assist2009/skill_builder_data_corrected_collapsed.csv
#   data/raw/assist2015/2015_100_skill_builders_main_problems.csv     (Drive id 0B_hO8cnpcIMgUGZzRnh3bHJrSjQ, linked from the ASSISTments 2015 page)
python scripts/run_assist_baselines.py --dataset assist2009 --smoke      # 2% of the users, fold 0, 1 epoch: minutes, separate directories
python scripts/run_assist_baselines.py --dataset assist2009              # 6 models x 5 folds, resumable
python scripts/run_assist_baselines.py --dataset assist2015 --fold 0     # fold 0 first to time it, then --fold 1 2 3 4
python eval/baselines.py report                                          # summary csv, table.md and figures/baselines_auc.png
```

The script flags are `--dataset`, `--model` (default all six), `--fold` (default 0 to 4) and `--smoke`; `--device auto` picks CUDA, else
Apple MPS, else CPU (on a Mac DKVMN and AKT run on the CPU: at pyKT's batch size 256 they need more than 10 GiB of Metal memory, and about 9 GB of RAM on the CPU).
Each (model, fold) runs in its own process, watched for memory (`--mem-limit-mb`, default 11000), and `caffeinate` keeps the Mac awake while it
runs (not on battery with the lid closed: it slept once overnight, so plug in). Rows are appended to `results/baselines.csv` as each finishes and
skipped on the next call, so an interrupted run resumes. The processed data goes to `data/processed/<dataset>` (gitignored), one fresh directory per dataset;
it is rebuilt, never reused, if the raw file or any setting changed. A smoke run uses `data/processed/<dataset>_smoke` and
`results/tmp/smoke_baselines.csv`, deletes what an earlier smoke run left, and never touches the full-run files. The wall time of every run is
logged and stored in `hyperparams_json.wall_seconds`.

Run chosen models on Colab with a T4 (`notebooks/baselines_pykt.ipynb`, which calls the same script). The notebook has a **parameters cell**:

```python
DATASET = "assist2015"          # assist2009 or assist2015
MODELS = ["dkvmn", "akt"]       # any of bkt, dkt, dkvmn, sakt, akt, glasskt
FOLDS = [0]                     # 0 to 4
SMOKE = False                   # True: 2% of the users, 1 epoch, a few minutes
```

1. In Colab add a secret `GITHUB_TOKEN` (read-only access to this private repo) and enable notebook access; choose Runtime > T4 GPU.
2. Upload `notebooks/baselines_pykt.ipynb` (File > Upload notebook; it is on branch `m1/assist2015`). Set the parameters, then run the cells in order. The
   first run asks for Google Drive access. The install cell pins the packages above (restart the session if Colab asks, then run again from the top).
3. Raw data is read from `MyDrive/glasskt_baselines/raw/<dataset>/` (ASSIST2015: `2015_100_skill_builders_main_problems.csv`) and downloaded
   there from its public Drive link if missing. ASSIST2017 is not part of the plan (access approval was not obtained).
4. Run `SMOKE = True` first (a few minutes) to check the setup, then the real run. After **epoch 3** of every pyKT model the run prints the time per epoch
   and the worst-case time for 5 folds (pyKT stops early after 10 epochs without improvement, so the real time is usually shorter).
5. Rows go to `results/colab_<dataset>.csv` and are copied to `MyDrive/glasskt_baselines/colab_<dataset>.csv` **after every model**. If Colab
   disconnects, rerun the notebook: it resumes from the file on Drive and skips finished rows. DKVMN and AKT on ASSIST2015 are hours per fold, so run
   one fold per session (`FOLDS = [0]`, then `[1]`, and so on).
6. The last cell lists the rows and downloads the CSV. On the laptop validate and merge it:

```bash
cd ml/glasskt
python scripts/merge_colab_results.py ~/Downloads/colab_assist2015.csv --dry-run   # validate only
python scripts/merge_colab_results.py ~/Downloads/colab_assist2015.csv             # validate, then append to results/baselines.csv
python eval/baselines.py report                                                    # summary, table and figure
```

`scripts/merge_colab_results.py` merges nothing unless every row passes: the right columns, known datasets, models and folds, finite metrics in
0 to 1, no duplicate (dataset, model, fold) in the Colab file, no key that already exists in `results/baselines.csv` with different values (an
identical row is skipped), the scored targets (`n_targets`, `n_positive`, `n_repeat_rows`) equal to those of the local run of the same dataset and
fold (so every fold must first have run locally), and for the pyKT models an `auc_pykt` within 0.001 of `auc` (on a dataset with repeat rows, where the
shared targets differ from pyKT's rows by design, the strict check is our scorer on all rows pyKT scores against pyKT's own AUC). It lists every
problem, not just the first.

Smoke test of the notebook on the laptop: set `SMOKE = True` and run it (`data/processed/<dataset>_smoke`, `results/tmp/`, not committed).

pyKT quirks handled in `glasskt.pykt_adapter` (the models and the data are not changed): the `turtle` import, `torch.cuda` tensors in
its data loader, tuple user ids under pandas 2, stray bytes in ASSIST2009, `timeTaken` written as `778000.0` for ASSIST2017 (its own reader
rejects it), its loss casting to `.double()` (unsupported on Apple MPS; float32 BCE is used there), and its `.pkl` caches (deleted before each run).
`vendor/pykt_wandb_predict.py` is pyKT's own `wandb_predict.py` at v0.0.38, unedited (`vendor/README.md`).

## Hyperparameter sensitivity (handbook, Member 1 page)

`make hparam` (or `python eval/hparam_sensitivity.py run` then `report`) trains GlassKT on the synthetic set with one setting changed at a time
from the default (lr 1e-3, hidden 64, dropout 0.2, decay init 0.1), 5 folds each, through the same code path as the baselines. The full grid is skipped, as the
handbook says. The default reproduces the five synthetic GlassKT rows of `results/baselines.csv` exactly (the run aborts if it does not). Outputs:
`results/hparam_sensitivity.csv` (one row per run), `results/hparam_sensitivity_summary.csv`, `results/hparam_sensitivity.md` and
`figures/hparam_sensitivity.png`. The decay values (0.01 and 1.0) are our choice: the handbook names none.

Test AUC, mean over 5 folds (default 0.6640): lr 1e-4 0.6640, lr 1e-5 0.6465, hidden 128 0.6612, hidden 256 0.6580, dropout 0.5 0.6664, decay init 0.01 0.6641,
decay init 1.0 0.6434. Reading: the default is at or near the best everywhere. A strong initial decay (1.0) costs about 0.02 AUC, while 0.01 and 0.1 are the same;
lr 1e-4 matches the default but needs about three times the epochs; a larger hidden size does not help (256 is 0.006 worse); dropout 0.5 gains 0.0024, below the
screening threshold (2 standard errors and 0.005 AUC). **lr 1e-5 hit the 50-epoch cap in all 5 folds**, so that row says what the learning rate gives within the fixed
budget, not what it gives at convergence (`max_epochs` was not raised). With 5 folds and one seed this is a screen, not a significance test.

## Limitations to state in the report (handbook: "Known limitations")

- **Circular evaluation.** GlassKT is calibrated on synthetic students, and PathForge trains inside a GlassKT-driven simulator, so those results hold inside our
  simulation. The synthetic comparison favours GlassKT (AUC 0.6640 against 0.6388 for the best other model) because the generator has the prerequisite structure
  GlassKT is built around. On real data there is no such advantage: GlassKT is at parity with DKT on ASSIST2009 without repeat rows (0.7562 against 0.7536) and on
  ASSIST2015 (0.7263 against 0.7268, inside the fold std), and behind the pyKT models on ASSIST2009 all targets (a leakage artifact, see the table footnote).
- **The bottleneck is reliable for the asked concept only.** Prerequisite blame is not supported (faithfulness section; recovery results in CLAUDE.md): read a
  bottleneck other than the asked concept as a hint. The faithfulness check holds for this simulator only.
- **ASSISTments runs are concept level with no prerequisites and difficulty 0**, so they test the transformer and the mastery head, not the structured attribution.
  ASSIST2017 was not run. pyKT scores repeat rows of multi-skill questions on which its neural models can read the previous row's answer, so use the "no repeat rows" AUC.
- **Sensitivity is a screen:** 5 folds, one seed, synthetic data only, and the lr 1e-5 row is limited by the 50-epoch cap.
- **Mixed devices:** ASSIST2009 fold 0 and the ASSIST2015 fast models ran on a Mac, the rest on a Colab T4. The metrics do not move with the device (fold std at most 0.003 AUC).

## Explainability faithfulness (handbook, Member 1 page)

`make faithfulness` (`eval/faithfulness.py`) measures, on the wrong verified answers of test fold 0, how much the predicted pass probability of the item
just answered wrong rises when the mastery of the named bottleneck c* is set to 1.0, against setting a random concept to 1.0. Outputs:
`results/faithfulness_fold0.csv` (one row per item and rule) and `results/faithfulness_fold0.md` (all tables, with 95% bootstrap CIs).

**The literal number is true by construction and is not evidence.** The head reads only the required concepts R, so a concept outside R changes the
prediction by exactly 0, and the deployed rule blames the asked concept (always in R) on 98% of items. The literal gap is +0.488 (gated rule, deployed) and
+0.418 (plain margin rule). The report therefore adds controls (a random candidate, a random required concept, an oracle) and a **generator-side check** that
uses the simulator's true state and `p_correct_fn`, never the model:

| fold 0, n = 4,444 per rule | gated (deployed) | margin (plain) |
|---|---|---|
| true pass-probability rise from fixing c* (random concept) | +0.256 (+0.001) | +0.243 (+0.002) |
| true rise from fixing the generator's true bottleneck | +0.271 | +0.271 |
| c* equals the true bottleneck | 81.3% | 74.9% |
| when the truth is a prerequisite (824 items): c* equals it | 2.3% | 27.3% |

So blaming c* really does raise the true pass probability, but c* names the true bottleneck about as often as always blaming the asked concept (81.5%), and
prerequisite blame is not supported: the deployed rule is worse than random there, and the plain margin rule is better but blames a concept outside R on 17.7% of items
(delta 0 by construction). This agrees with the recovery results in CLAUDE.md. It holds for this simulator only, which shares the model's softmin structure; it
says nothing about real students. The CSV is for test fold 0 with the committed weights (trained on fold 0); another fold would need weights trained on it.

"""The pyKT / pyBKT adapters. Skipped when pykt-toolkit or pyBKT is not installed (`pip install "glasskt[baselines]"`)."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("pyBKT")

from glasskt import pykt_adapter as pa  # noqa: E402

try:
    pa.ensure_pykt()  # applies the turtle / CUDA patches first; a bare `import pykt` fails on Pythons without tkinter
except ImportError:
    pytest.skip("pykt-toolkit is not installed", allow_module_level=True)
from glasskt.baselines import synth_windows  # noqa: E402
from glasskt.synth import generate, write_csv, write_folds  # noqa: E402


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("synth")
    result = generate(60, 42)
    write_csv(result.rows, d / "synth.csv")
    write_folds(result.groups, 42, d / "folds.json")
    return d / "synth.csv", d / "folds.json"


@pytest.fixture(scope="module")
def pykt_dir(data, tmp_path_factory):
    out = tmp_path_factory.mktemp("pykt")
    return out, pa.write_synth_for_pykt(*data, 0, out)


def test_written_files_follow_pykt_format_and_our_split(data, pykt_dir):
    csv, folds_path = data
    out, config_path = pykt_dir
    cfg = pa.load_config(config_path, "synth")
    folds = json.loads(folds_path.read_text())["folds"]
    verified_len = pd.read_csv(csv, usecols=["student_id", "correct"]).query("correct != -1").groupby("student_id").size()
    assert cfg["num_c"] == cfg["num_q"] == 15 and cfg["maxlen"] == int(verified_len.max()) and cfg["folds"] == [0, 1, 2, 3]
    tv, test = pd.read_csv(out / "train_valid_sequences.csv"), pd.read_csv(out / "test_sequences.csv")
    assert set(test["uid"]) == set(folds[0]) and set(test["fold"]) == {-1}               # test = our fold 0
    assert set(tv[tv["fold"] == 0]["uid"]) == set(folds[1])                              # validation = fold (0 + 1) % 5
    assert set(tv[tv["fold"] != 0]["uid"]) == set(folds[2]) | set(folds[3]) | set(folds[4])
    row = test.iloc[0]
    responses = row["responses"].split(",")
    assert len(responses) == cfg["maxlen"]                                               # padded to maxlen with -1 (the longest sequence: no chunking)
    assert row["selectmasks"].split(",").count("1") == cfg["maxlen"] - responses.count("-1")
    verified = pd.read_csv(csv, usecols=["student_id", "correct"])
    verified = verified[verified["correct"] != -1]
    assert int(sum(len(r.split(",")) - r.split(",").count("-1") for r in test["responses"])) == int(verified["student_id"].isin(folds[0]).sum())


def scored(windows):
    """(number of scored targets, number of right answers among them) of a Windows object."""
    n = right = 0
    for i in range(len(windows)):
        lo = max(int(windows.new_from[i]), 1)
        hi = int(windows.length[i])
        n += hi - lo
        right += int(windows.y[i, lo:hi].sum())
    return n, right


def test_pykt_sequences_give_gl_the_same_targets_as_our_windows(data, pykt_dir):
    _, config_path = pykt_dir
    ours = synth_windows(*data, 0)
    theirs = pa.pykt_windows(pa.load_config(config_path, "synth"), 0)
    for split in ("train", "val", "test"):
        assert scored(ours[split]) == scored(theirs[split]), split                       # the same steps, the same labels
    assert len(theirs["test"]) == len(json.loads(data[1].read_text())["folds"][0])        # one chunk per student here


def test_multi_skill_repeats_are_merged_into_a_multi_hot_step(tmp_path):
    rows = [{"fold": 0, "uid": 7, "concepts": "3,5,2,2,9,-1,-1", "responses": "1,1,0,0,1,-1,-1", "is_repeat": "0,1,0,1,0,-1,-1",
             "selectmasks": "1,1,1,1,1,-1,-1"},
            {"fold": 0, "uid": 8, "concepts": "4,4,-1", "responses": "1,0,-1", "is_repeat": "0,0,-1", "selectmasks": "1,1,-1"}]
    path = tmp_path / "seqs.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    seqs = pa.sequences_from_pykt(path, {0}, 12)
    first = seqs[0]
    assert first.q.shape == (3, 12) and first.y.tolist() == [1, 0, 1]                    # five positions, three interactions
    assert first.q[0].nonzero()[0].tolist() == [3, 5] and first.q[1].nonzero()[0].tolist() == [2] and first.q[2].nonzero()[0].tolist() == [9]
    assert (first.d == 0).all()
    second = seqs[1]
    assert second.q.shape == (2, 12)
    assert second.bucket.tolist() == [0, 1]       # unseen: 0; concept 4 was last seen 1 step back: floor(log2(1 + 1)) = 1
    w = pa.windows_from_pykt(path, {0}, 12)
    assert len(w) == 2 and w.length.tolist() == [3, 2] and (w.new_from == 0).all()


def test_bkt_frames_drop_padding_and_mark_targets(pykt_dir):
    out, _ = pykt_dir
    frame = pa.bkt_frames(out / "test_sequences.csv", {-1}, "te")
    assert set(frame.columns) == {"user_id", "skill_name", "correct", "order_id", "target"}
    assert (frame["correct"].isin([0, 1])).all()
    first = frame[frame["user_id"] == "te0"]
    assert first["order_id"].tolist() == list(range(len(first))) and first["target"].tolist() == [False] + [True] * (len(first) - 1)


def test_pyBKT_scores_the_same_targets(data, pykt_dir):
    out, config_path = pykt_dir
    result = pa.run_bkt(config_path, "synth", 0)
    theirs = pa.pykt_windows(pa.load_config(config_path, "synth"), 0)
    n, right = scored(theirs["test"])
    assert (result["scoring"]["n_targets"], result["scoring"]["n_positive"]) == (n, right)
    assert 0.4 < result["auc"] < 1.0 and result["params"] == 4 * 15 and result["hyperparams"]["targets_without_a_model"] == 0


@pytest.mark.parametrize("name", ["dkt", "akt"])
def test_a_pykt_model_trains_with_pykt_defaults_and_is_scored_on_the_same_targets(name, data, pykt_dir):
    out, config_path = pykt_dir
    result = pa.run_pykt_model(name, config_path, "synth", 0, out, epochs=1)
    theirs = pa.pykt_windows(pa.load_config(config_path, "synth"), 0)
    n, right = scored(theirs["test"])
    assert (result["scoring"]["n_targets"], result["scoring"]["n_positive"]) == (n, right)
    hp = result["hyperparams"]
    assert hp["batch_size"] == 256 and hp["patience"] == 10 and hp["emb_type"] == "qid" and hp["max_epochs"] == 1
    assert hp["learning_rate"] == pa.PYKT_MODELS[name]["learning_rate"]
    assert np.isfinite([result["auc"], result["acc"], result["f1"], result["rmse"]]).all() and result["params"] > 1000
    # pyKT's own wandb_predict.py was run on the checkpoint and agrees with our scorer on the rows it scores
    check = hp["pykt_crosscheck"]
    assert result["auc_pykt"] == check["auc_pykt"] and check["scorer_vs_pykt_all_rows"] < 1e-4 < pa.AUC_TOLERANCE
    assert check["n_rows_pykt"] == sum(len(k) for k in pa.scored_targets(out / "test_sequences.csv", {-1}).chunk_keep)
    assert result["auc"] == pytest.approx(result["auc_pykt"], abs=pa.AUC_TOLERANCE)   # no repeat rows in the synthetic data: identical targets
    # nothing reached an embedding out of range, and the log says how close it came
    assert hp["index_ranges"] and all(0 <= lo and hi < size for lo, hi, size in hp["index_ranges"].values())


def test_a_scorer_that_disagrees_with_pykts_own_auc_fails_the_run(data, pykt_dir, monkeypatch):
    out, config_path = pykt_dir
    real = pa.pykt_reference_auc
    monkeypatch.setattr(pa, "pykt_reference_auc", lambda *a, **k: {**real(*a, **k), "auc_pykt": real(*a, **k)["auc_pykt"] + 0.01})
    with pytest.raises(pa.CrossCheckError, match=r"synth dkt fold 0: AUC disagreement above 0.001: our AUC on all rows pyKT scores is"):
        pa.run_pykt_model("dkt", config_path, "synth", 0, out, epochs=1)


def test_compat_patches_do_not_break_a_second_call():
    assert pa.ensure_pykt() is pa.ensure_pykt()


def test_scored_targets_leave_out_the_repeat_rows_of_a_chunks_first_question(tmp_path):
    rows = [{"fold": 0, "uid": 7, "concepts": "3,5,2,2,9,-1,-1", "responses": "1,1,0,0,1,-1,-1", "is_repeat": "0,1,0,1,0,-1,-1",
             "selectmasks": "1,1,1,1,1,-1,-1"},
            {"fold": 0, "uid": 8, "concepts": "4,4,-1", "responses": "1,0,-1", "is_repeat": "0,0,-1", "selectmasks": "1,1,-1"}]
    path = tmp_path / "seqs.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    t = pa.scored_targets(path, {0})
    # pyKT scores rows 1..n-1 of each chunk: [5,2,2,9] and [4]; the repeat row 5 belongs to the first question, which no model predicts
    assert t.keep.tolist() == [False, True, True, True, True]
    assert t.y.tolist() == [0, 0, 1, 0]                       # question 2 appears as two rows, then 9, then chunk two's second step
    assert t.repeat.tolist() == [False, True, False, False]
    assert t.step_sizes.tolist() == [2, 1, 1]                 # rows per merged step a window scores
    p = np.array([0.9, 0.2, 0.2, 0.7, 0.3])                   # one prediction per row pyKT scores
    y = np.array([1, 0, 0, 1, 0])
    out = pa.score_pykt_rows(p, y, t)
    assert out["scoring"]["n_targets"] == 4 and out["scoring"]["n_repeat_rows"] == 1 and "auc_without_repeat_rows" in out["scoring"]
    assert "auc_all_pykt_rows" in out["scoring"]               # the AUC over all 5 rows pyKT scores, for the cross-check
    with pytest.raises(ValueError, match="sequence 0: the labels pyKT's loader produced differ"):
        pa.score_pykt_rows(p, np.array([1, 0, 1, 1, 0]), t)    # labels that differ from the file's responses are refused


def two_sequence_targets(tmp_path):
    rows = [{"fold": -1, "uid": 7, "concepts": "3,5,2,2,9,-1,-1", "responses": "1,1,0,0,1,-1,-1", "is_repeat": "0,1,0,1,0,-1,-1",
             "selectmasks": "1,1,1,1,1,-1,-1"},
            {"fold": -1, "uid": 8, "concepts": "4,4,-1", "responses": "1,0,-1", "is_repeat": "0,0,-1", "selectmasks": "1,1,-1"}]
    pd.DataFrame(rows).to_csv(tmp_path / "t.csv", index=False)
    return pa.scored_targets(tmp_path / "t.csv", {-1})


def test_predictions_are_aligned_per_sequence_and_a_shape_mismatch_names_the_sequence(tmp_path):
    t = two_sequence_targets(tmp_path)
    parts = [(np.array([0.9, 0.2, 0.2, 0.7]), np.array([1, 0, 0, 1])), (np.array([0.3]), np.array([0]))]
    assert pa.score_pykt_parts(parts, t)["scoring"]["n_targets"] == 4
    # failure B: predictions from a smaller (smoke) test set against a larger one's rows
    with pytest.raises(ValueError, match="predictions for 1 sequences but the test file has 2.*stale"):
        pa.score_pykt_parts(parts[:1], t, "assist2009 dkt fold 0")
    short = [(np.array([0.9, 0.2, 0.2]), np.array([1, 0, 0])), parts[1]]
    with pytest.raises(ValueError, match="sequence 0: 3 predictions and 3 labels but the test file has 4 scored rows"):
        pa.score_pykt_parts(short, t)
    with pytest.raises(ValueError, match="2 predictions and 2 labels but the test file has 5 scored rows"):
        pa.score_pykt_rows(np.array([0.1, 0.2]), np.array([1, 0]), t)    # the flat form is checked too


def test_set_pykt_device_moves_the_string_and_torch_device_globals():
    import importlib

    im, tm = importlib.import_module("pykt.models.init_model"), importlib.import_module("pykt.models.train_model")
    original_loss = getattr(tm, "_cal_loss_original", tm.cal_loss)
    pa.set_pykt_device("cpu")
    assert im.device == "cpu" and tm.device == torch.device("cpu") and tm.cal_loss is original_loss
    pa.set_pykt_device("mps")                                   # only names the device; nothing is moved
    assert im.device == "mps" and tm.device == torch.device("mps") and tm.cal_loss is not original_loss
    pa.set_pykt_device("cpu")
    assert tm.cal_loss is original_loss                         # pyKT's own loss is back
    assert pa.resolve_device("cpu") == "cpu" and pa.resolve_device("auto") in ("cpu", "mps", "cuda")


def fake_assist(path, dataset, users=80, seed=0):
    """A small ASSISTments-shaped CSV (only the columns pyKT's preprocessing reads, plus one it ignores)."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(users):
        for t in range(int(rng.integers(8, 40))):
            skill = int(rng.integers(0, 12))
            correct, problem = int(rng.random() < 0.6), skill * 5 + int(rng.integers(0, 5))
            if dataset == "assist2015":
                rows.append({"user_id": u + 100, "log_id": 5000 * u + t, "sequence_id": 7000 + skill, "correct": correct})
            elif dataset == "assist2009":
                rows.append({"order_id": 1000 * u + t, "user_id": u + 100, "problem_id": problem, "skill_id": skill, "correct": correct, "answer_text": "x"})
            else:
                rows.append({"studentId": f"s{u}", "skill": f"skill{skill}", "problemId": problem, "startTime": 1_500_000_000 + 600 * t + u,
                             "timeTaken": 12.5 + t, "correct": correct, "hint": 0})
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def assist09(tmp_path_factory):
    d = tmp_path_factory.mktemp("a09")
    raw = fake_assist(d / "raw" / "skill_builder.csv", "assist2009")
    return raw, d / "processed", pa.preprocess_assist("assist2009", raw, d / "processed")


def test_preprocessing_checks_the_config_against_every_split(assist09):
    raw, work, config_path = assist09
    cfg = pa.load_config(config_path, "assist2009")
    report = json.loads((work / pa.MANIFEST).read_text())["index_report"]
    assert report["num_c"] == cfg["num_c"] == report["max_concept_id"] + 1       # num_c covers the largest concept id of ALL the splits
    assert set(report["files"]) == {"train_valid_sequences.csv", "test_sequences.csv", "test_window_sequences.csv"}
    assert all(e["concepts"]["min"] == 0 and e["concepts"]["padding"] > 0 for e in report["files"].values())   # padding is -1, never a real id


def test_a_config_that_is_too_small_for_the_data_is_refused(assist09, tmp_path):
    """Failure A: a data_config.json from a smaller (smoke) run says num_c = 5 while the sequences hold concept ids up to 11."""
    _, _, config_path = assist09
    all_cfg = json.loads(config_path.read_text())
    all_cfg["assist2009"]["num_c"] = 5
    stale = tmp_path / "data_config.json"
    stale.write_text(json.dumps(all_cfg))
    with pytest.raises(ValueError, match=r"concepts ids 0\.\.\d+ but data_config.json says num_c = 5 .*does not belong to these files"):
        pa.index_report(stale, "assist2009")
    from pykt.models.init_model import init_model

    model_config = {k: v for k, v in pa.PYKT_MODELS["dkt"].items() if k != "learning_rate"}
    model = init_model("dkt", model_config, all_cfg["assist2009"], "qid")       # a table sized from the too-small num_c
    guard = pa.install_index_guards(model, "dkt.")
    x = torch.tensor([[11 + 5 * 1]])                       # concept 11 answered right: 11 + num_c * 1 = 16, the table has 2 * 5 = 10 rows
    with pytest.raises(IndexError, match=r"dkt\.interaction_emb: embedding index out of range: min 16, max 16, table size 10"):
        model.interaction_emb(x)
    guard.remove()


def test_a_directory_is_reused_only_for_the_same_settings_and_a_rebuild_leaves_nothing_behind(assist09, tmp_path):
    raw, _, _ = assist09
    work = tmp_path / "w"
    config_path = pa.preprocess_assist("assist2009", raw, work)
    stamp = config_path.stat().st_mtime_ns
    assert pa.preprocess_assist("assist2009", raw, work) == config_path and config_path.stat().st_mtime_ns == stamp   # same settings: reused
    stale_cache, keep = work / "train_valid_sequences.csv_0.pkl", work / "notes.txt"
    stale_cache.write_bytes(b"from another run")
    keep.write_text("mine")
    pa.preprocess_assist("assist2009", raw, work, subsample=0.5)                  # other settings: rebuilt from nothing
    assert not stale_cache.exists() and keep.read_text() == "mine"                 # caches go, files that are not ours stay
    assert json.loads((work / pa.MANIFEST).read_text())["subsample"] == 0.5
    assert pa.load_config(work / "data_config.json", "assist2009")["num_c"] <= 12


def test_the_raw_directory_cannot_be_the_processed_directory(assist09):
    raw, _, _ = assist09
    with pytest.raises(ValueError, match="separate processed-data directory"):
        pa.preprocess_assist("assist2009", raw, raw.parent)
    assert raw.exists()


def test_a_stale_pykt_cache_is_caught_and_purged(assist09, tmp_path):
    """Failure B: pyKT reuses `<file>_<folds>.pkl` without comparing it with the CSV it was made from."""
    import shutil

    from pykt.datasets.init_dataset import init_dataset4train

    _, work, config_path = assist09
    w = tmp_path / "w"
    shutil.copytree(work, w)
    all_cfg = json.loads(config_path.read_text())
    all_cfg["assist2009"]["dpath"] = str(w)
    cfg = all_cfg["assist2009"]
    init_dataset4train("assist2009", "dkt", all_cfg, 0, 256)                      # builds the .pkl caches from the full files
    test = pd.read_csv(w / "test_sequences.csv")
    test.head(2).to_csv(w / "test_sequences.csv", index=False)                    # then the CSV changes (another run, a smoke set)
    loaders = init_dataset4train("assist2009", "dkt", all_cfg, 0, 256)            # pyKT silently reads the stale cache
    assert len(loaders[2].dataset) == len(test) != 2
    with pytest.raises(ValueError, match=rf"test loader holds {len(test)} sequences but .* has 2 .*stale cache"):
        pa.check_loaders(cfg, 0, *loaders[:3])
    assert pa.purge_pykt_caches(w) >= 3
    pa.check_loaders(cfg, 0, *init_dataset4train("assist2009", "dkt", all_cfg, 0, 256)[:3])


def test_assist2017_use_times_are_written_as_integers_pykts_reader_accepts(tmp_path):
    """pyKT writes ASSIST2017's rounded timeTaken as `12500.0`; its own reader then fails on int('12500.0')."""
    from pykt.datasets.data_loader import KTDataset

    raw = fake_assist(tmp_path / "raw" / "a17.csv", "assist2017")
    config_path = pa.preprocess_assist("assist2017", raw, tmp_path / "p")
    cfg = pa.load_config(config_path, "assist2017")
    lines = (tmp_path / "p" / "data.txt").read_text().splitlines()
    assert lines[5].split(",")[0] == "12500" and ".0" not in lines[5]             # the first user's first row took 12.5 s: 12500 ms, not 12500.0
    ds = KTDataset(str(tmp_path / "p" / cfg["train_valid_file"]), cfg["input_type"], {0})
    assert len(ds) > 0


def test_assist2015_has_one_concept_per_row_no_questions_and_zero_repeat_rows(tmp_path):
    """ASSIST2015 (pyKT: `sequence_id` is the concept, no question ids): the repeat-row count is 0, every model scores the same
    targets, AKT runs without question embeddings, and pyKT's own predict script agrees with our scorer."""
    raw = fake_assist(tmp_path / "raw" / "2015_100_skill_builders_main_problems.csv", "assist2015")
    config_path = pa.preprocess_assist("assist2015", raw, tmp_path / "p")
    cfg = pa.load_config(config_path, "assist2015")
    report = json.loads((tmp_path / "p" / pa.MANIFEST).read_text())["index_report"]
    assert cfg["input_type"] == ["concepts"] and cfg["num_q"] == 0 and cfg["num_c"] == 12
    assert report["repeat_rows"] == {"train_valid_sequences.csv": 0, "test_sequences.csv": 0}
    assert all(e["repeat_rows"] == 0 for e in report["files"].values())
    results = {}
    for name in ("dkt", "akt"):
        results[name] = pa.run_pykt_model(name, config_path, "assist2015", 0, tmp_path / "p", epochs=1)
    results["bkt"] = pa.run_bkt(config_path, "assist2015", 0)
    results["glasskt"] = pa.run_glasskt_on_pykt(cfg, 0, epochs=1)
    assert len({(r["scoring"]["n_targets"], r["scoring"]["n_positive"]) for r in results.values()}) == 1
    assert all(r["scoring"]["n_repeat_rows"] == 0 and "auc_without_repeat_rows" not in r["scoring"] for r in results.values())
    for name in ("dkt", "akt"):
        assert results[name]["auc"] == pytest.approx(results[name]["auc_pykt"], abs=pa.AUC_TOLERANCE)   # no repeat rows: identical targets
        assert results[name]["hyperparams"]["pykt_crosscheck"]["scorer_vs_pykt_all_rows"] < 1e-4


def test_epoch_progress_reports_the_time_per_epoch_and_the_projection_after_epoch_3():
    now = [1000.0]
    echoed = []
    progress = pa.EpochProgress("assist2015 akt fold 0", 200, echo=echoed.append, clock=lambda: now[0])
    for epoch in range(1, 13):
        now[0] += 250.0                                    # 250 s per epoch
        print(f"Epoch: {epoch}, validauc: 0.7, validacc: 0.7, best epoch: 1", file=progress)
        print("            testauc: 0.7, testacc: 0.7", file=progress)     # pyKT's second line per epoch is not an epoch
    assert len(echoed) == 2                                # the epoch 3 report, then the epoch 10 heartbeat
    assert echoed[0] == ("[progress] assist2015 akt fold 0: 250 s per epoch (mean of the first 3, validation included). "
                         "Worst case, no early stop (200 epochs): 13.9 h per fold, 69.4 h for 5 folds.")
    assert echoed[1] == "[progress] assist2015 akt fold 0: epoch 10, 42 min so far"
    assert progress.per_epoch == 250.0 and "Epoch: 12," in progress.getvalue()      # the output is still kept for train.log


def test_each_dataset_has_its_own_pykt_columns_and_user_column():
    assert set(pa.PYKT_COLUMNS) == set(pa.USER_COLUMN) == {"assist2009", "assist2015", "assist2017"}
    assert all(pa.USER_COLUMN[d] in cols for d, cols in pa.PYKT_COLUMNS.items())

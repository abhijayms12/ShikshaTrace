"""The pyKT / pyBKT adapters. Skipped when pykt-toolkit or pyBKT is not installed (`pip install "glasskt[baselines]"`)."""
import json

import numpy as np
import pandas as pd
import pytest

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
    with pytest.raises(ValueError, match="not aligned"):
        pa.score_pykt_rows(p, np.array([1, 0, 1, 1, 0]), t)    # labels that differ from the shared targets are refused

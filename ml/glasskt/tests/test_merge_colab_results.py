"""scripts/merge_colab_results.py: every check that must stop a Colab CSV from being merged, and the merge itself."""
import csv
import importlib.util
import json
from pathlib import Path

import pytest

from glasskt.baselines import RESULT_FIELDS

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "merge_colab_results.py"
spec = importlib.util.spec_from_file_location("merge_colab_results", SCRIPT)
merge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(merge)

TARGETS = {"n_targets": 100000, "n_positive": 74000, "n_repeat_rows": 0}


def row(dataset="assist2015", model="dkvmn", fold=0, auc=0.80, auc_pykt="same", targets=None, scorer_gap=None, params=1000, **over):
    hyper = {"scoring": dict(targets or TARGETS), "device": "cuda", "wall_seconds": 12.5}
    if scorer_gap is not None:
        hyper["pykt_crosscheck"] = {"scorer_vs_pykt_all_rows": scorer_gap}
    if auc_pykt == "same":
        auc_pykt = auc if model in merge.PYKT_MODELS else ""
    r = {"dataset": dataset, "model": model, "fold": fold, "auc": auc, "auc_pykt": auc_pykt, "acc": 0.75, "f1": 0.84, "rmse": 0.41,
         "params": params, "train_seconds": 5.0, "hyperparams_json": json.dumps(hyper)}
    r.update(over)
    return {k: str(v) for k, v in r.items()}


def local_rows(dataset="assist2015", folds=(0,), targets=None):
    return [row(dataset, m, f, targets=targets) for f in folds for m in ("bkt", "dkt", "sakt", "glasskt")]


def write(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        w.writeheader()
        w.writerows(rows)


def problems_of(colab, local=None):
    return merge.validate(colab, local_rows() if local is None else local)[0]


def test_consistent_rows_pass():
    problems, new, notes = merge.validate([row(model="dkvmn"), row(model="akt", auc=0.81)], local_rows())
    assert problems == [] and len(new) == 2 and notes == []


def test_scored_targets_must_match_the_local_run_of_the_same_fold():
    bad = row(model="dkvmn", targets={"n_targets": 99999, "n_positive": 74000, "n_repeat_rows": 0})
    assert any("scored targets" in p and "differ from the local run's" in p for p in problems_of([bad]))
    wrong_positives = row(model="akt", targets={"n_targets": 100000, "n_positive": 70000, "n_repeat_rows": 0})
    assert any("scored targets" in p for p in problems_of([wrong_positives]))


def test_a_fold_without_a_local_run_cannot_be_validated():
    assert any("no local run of this dataset and fold" in p for p in problems_of([row(fold=3)]))
    assert any("no local run" in p for p in problems_of([row(dataset="assist2009")]))


def test_local_rows_that_disagree_with_each_other_are_reported():
    local = local_rows() + [row(model="akt", targets={"n_targets": 5, "n_positive": 3, "n_repeat_rows": 0})]
    assert any("local rows of this dataset and fold disagree" in p for p in problems_of([row(model="dkvmn")], local))


def test_our_auc_must_match_pykts_own_within_0_001_when_there_are_no_repeat_rows():
    assert problems_of([row(model="dkvmn", auc=0.8000, auc_pykt=0.8009)]) == []         # gap 0.0009
    bad = problems_of([row(model="dkvmn", auc=0.8000, auc_pykt=0.8011)])                  # gap 0.0011
    assert len(bad) == 1 and "differ by" in bad[0] and "limit 0.001" in bad[0]


def test_a_pykt_model_without_the_cross_check_is_refused_but_bkt_and_glasskt_need_none():
    assert any("pyKT model without auc_pykt" in p for p in problems_of([row(model="akt", auc_pykt="")]))
    local = [row(model="dkt"), row(model="sakt")]                         # the local run has no BKT or GlassKT row yet
    assert problems_of([row(model="bkt", auc_pykt=""), row(model="glasskt", auc_pykt="")], local) == []


def test_with_repeat_rows_the_strict_check_is_our_scorer_against_pykt_on_the_same_rows():
    rep = {"n_targets": 61716, "n_positive": 39477, "n_repeat_rows": 9448}
    local = [row("assist2009", m, targets=rep) for m in ("bkt", "sakt", "glasskt")]
    ok = row(dataset="assist2009", model="dkt", auc=0.8222, auc_pykt=0.8233, targets=rep, scorer_gap=2e-7)        # shared-target gap 0.0011 is by design
    problems, new, notes = merge.validate([ok], local)
    assert problems == [] and len(new) == 1 and "repeat rows" in notes[0]
    bad = row(dataset="assist2009", model="dkt", auc=0.8222, auc_pykt=0.8233, targets=rep, scorer_gap=0.004)
    assert any("our scorer on all rows pyKT scores differs" in p for p in problems_of([bad], local))
    missing = row(dataset="assist2009", model="dkt", auc=0.8222, auc_pykt=0.8233, targets=rep)                    # no cross-check numbers recorded
    assert any("our scorer on all rows" in p for p in problems_of([missing], local))


def test_duplicates_in_the_colab_file_are_refused():
    problems = problems_of([row(model="dkvmn"), row(model="dkvmn", auc=0.81)])
    assert any("duplicate (dataset, model, fold) in the Colab file" in p for p in problems)


def test_a_key_already_in_the_results_file_is_skipped_if_identical_and_refused_if_not():
    local = local_rows() + [row(model="dkvmn")]
    problems, new, notes = merge.validate([row(model="dkvmn")], local)
    assert problems == [] and new == [] and "identical, skipped" in notes[0]
    problems, new, _ = merge.validate([row(model="dkvmn", auc=0.79)], local)
    assert new == [] and any("already in the results file with different values" in p for p in problems)


def test_unreadable_or_out_of_range_rows_are_refused():
    assert any("unknown dataset or model" in p for p in problems_of([row(model="transformer")]))
    assert any("unknown dataset or model" in p for p in problems_of([row(fold=7)]))
    assert any("unknown dataset or model" in p for p in problems_of([row(dataset="assist2012")]))
    assert any("metrics outside 0 to 1" in p for p in problems_of([row(model="dkvmn", auc=1.4, auc_pykt=1.4)]))
    assert any("metrics outside 0 to 1" in p for p in problems_of([row(model="dkvmn", acc="nan")]))
    assert any("cannot be read" in p for p in problems_of([row(model="dkvmn", hyperparams_json="not json")]))
    assert any("no parameters" in p for p in problems_of([row(model="dkvmn", params=0)]))


def test_every_problem_is_reported_not_just_the_first(tmp_path, capsys):
    colab, results = tmp_path / "c.csv", tmp_path / "r.csv"
    write(results, local_rows())
    write(colab, [row(model="dkvmn", auc=0.80, auc_pykt=0.85), row(model="akt", targets={"n_targets": 1, "n_positive": 1, "n_repeat_rows": 0})])
    assert merge.main([str(colab), "--results", str(results)]) == 1
    err = capsys.readouterr().err
    assert "2 problem(s); nothing merged" in err and "differ by" in err and "scored targets" in err
    assert len(merge.read_rows(results)) == 4                          # nothing written


def test_a_valid_file_is_merged_once_and_a_second_merge_changes_nothing(tmp_path, capsys):
    colab, results = tmp_path / "c.csv", tmp_path / "r.csv"
    write(results, local_rows())
    write(colab, [row(model="dkvmn"), row(model="akt", auc=0.81)])
    assert merge.main([str(colab), "--results", str(results), "--dry-run"]) == 0
    assert len(merge.read_rows(results)) == 4                          # a dry run writes nothing
    assert merge.main([str(colab), "--results", str(results)]) == 0
    merged = merge.read_rows(results)
    assert [(r["model"], r["fold"]) for r in merged][-2:] == [("dkvmn", "0"), ("akt", "0")] and len(merged) == 6
    assert list(merged[0].keys()) == RESULT_FIELDS and merged[-1]["auc"] == "0.81"
    assert merge.main([str(colab), "--results", str(results)]) == 0    # rerun: both rows are already there, identical
    assert len(merge.read_rows(results)) == 6 and "nothing to merge" in capsys.readouterr().out


def test_a_file_with_other_columns_is_refused(tmp_path, capsys):
    colab, results = tmp_path / "c.csv", tmp_path / "r.csv"
    write(results, local_rows())
    colab.write_text("dataset,model,fold,auc\nassist2015,dkvmn,0,0.8\n")
    assert merge.main([str(colab), "--results", str(results)]) == 1 and "are not the results columns" in capsys.readouterr().err


def test_a_results_file_from_before_auc_pykt_is_migrated_before_merging(tmp_path):
    colab, results = tmp_path / "c.csv", tmp_path / "r.csv"
    old = [c for c in RESULT_FIELDS if c != "auc_pykt"]
    with results.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=old)
        w.writeheader()
        w.writerows({c: r[c] for c in old} for r in local_rows())
    write(colab, [row(model="dkvmn")])
    assert merge.main([str(colab), "--results", str(results)]) == 0
    assert list(merge.read_rows(results)[0].keys()) == RESULT_FIELDS and len(merge.read_rows(results)) == 5

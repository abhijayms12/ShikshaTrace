"""scripts/run_assist_baselines.py: separate smoke and full directories, argument rules, the memory watchdog, the same-targets check."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from glasskt.baselines import append_result

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_assist_baselines.py"
spec = importlib.util.spec_from_file_location("run_assist_baselines", SCRIPT)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def parse(*argv):
    """The namespace the script builds, without running anything."""
    import argparse

    captured = {}
    original = script.drive
    script.drive = lambda a: captured.setdefault("a", a)
    try:
        script.main(list(argv))
    finally:
        script.drive = original
    assert isinstance(captured["a"], argparse.Namespace)
    return captured["a"]


def test_a_smoke_run_never_shares_a_directory_or_a_results_file_with_a_full_run():
    full, smoke = script.paths(parse("--dataset", "assist2017")), script.paths(parse("--dataset", "assist2017", "--smoke"))
    assert full["work"].name == "assist2017" and smoke["work"].name == "assist2017_smoke"
    assert full["work"] != smoke["work"] and full["out"] != smoke["out"]
    assert full["out"].name == "baselines.csv" and "tmp" in smoke["out"].parts
    assert full["raw"].name == "anonymized_full_release_competition_dataset.csv" and full["raw"].parent.name == "assist2017"
    assert script.paths(parse("--dataset", "assist2009"))["raw"].name == "skill_builder_data_corrected_collapsed.csv"
    p15 = script.paths(parse("--dataset", "assist2015"))     # pyKT's dname2paths: data/assist2015/2015_100_skill_builders_main_problems.csv
    assert p15["raw"].name == "2015_100_skill_builders_main_problems.csv" and p15["raw"].parent.name == "assist2015"
    assert p15["work"].name == "assist2015" and script.paths(parse("--dataset", "assist2015", "--smoke"))["work"].name == "assist2015_smoke"


def test_defaults_run_every_model_and_fold_and_epochs_are_for_smoke_runs_only():
    a = parse("--dataset", "assist2009")
    assert a.model == ["bkt", "dkt", "dkvmn", "sakt", "akt", "glasskt"] and a.fold == [0, 1, 2, 3, 4] and not a.smoke and a.epochs is None
    with pytest.raises(SystemExit):
        script.main(["--dataset", "assist2009", "--epochs", "1"])      # a capped full run would not be the models' defaults
    assert parse("--dataset", "assist2009", "--smoke", "--epochs", "2").epochs == 2


def test_in_process_runs_exactly_one_model_and_fold():
    with pytest.raises(SystemExit):
        script.main(["--dataset", "assist2009", "--in-process", "--model", "dkt", "akt", "--fold", "0"])


def test_the_watchdog_kills_a_step_over_the_memory_limit_and_reports_the_exit_code():
    hog = [sys.executable, "-c", "x = bytearray(300 * 1024 * 1024); import time; time.sleep(60)"]
    assert script.run_watched(hog, 150, "hog") == 137
    assert script.run_watched([sys.executable, "-c", "pass"], 2000, "fine") == 0
    assert script.run_watched([sys.executable, "-c", "raise SystemExit(3)"], 2000, "fails") == 3


def row(model, n_targets, n_positive):
    return {"auc": 0.6, "acc": 0.6, "f1": 0.5, "rmse": 0.5, "params": 1, "train_seconds": 1.0}, {"scoring": {"n_targets": n_targets, "n_positive": n_positive}}


def test_models_scored_on_different_targets_fail_loudly(tmp_path):
    out = tmp_path / "r.csv"
    for model, n in (("bkt", 100), ("dkt", 100)):
        m, h = row(model, n, 40)
        append_result(out, "assist2009", model, 0, m, h)
    script.check_same_targets(out, "assist2009", 0, {})
    m, h = row("akt", 99, 40)
    append_result(out, "assist2009", "akt", 0, m, h)
    with pytest.raises(ValueError, match="scored different targets"):
        script.check_same_targets(out, "assist2009", 0, {})
    script.check_same_targets(out, "assist2009", 1, {})                  # another fold is its own check


def test_the_script_documents_one_code_path_for_colab_and_local():
    text = SCRIPT.read_text()
    assert "caffeinate" in text and "--mem-limit-mb" in text and "wandb_predict" in text
    cells = json.loads((SCRIPT.parents[1] / "notebooks" / "baselines_pykt.ipynb").read_text())["cells"]
    code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    assert "scripts/run_assist_baselines.py" in code and "eval/baselines.py\", \"assist\"" not in code    # the notebook calls the script

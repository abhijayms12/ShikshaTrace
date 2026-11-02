import json
from dataclasses import replace

import numpy as np
import pytest

from glasskt import load_qmatrix
from glasskt.interactions import derive_steps_since_last
from glasskt.synth import (
    COLUMNS, GROUPS, N_FOLDS, SynthConfig, generate, make_folds, sanity_stats, write_csv, write_folds,
)

N = 50
QM = load_qmatrix()


@pytest.fixture(scope="module")
def result():
    return generate(N, 42, QM)


def by_student(rows):
    out = {}
    for r in rows:
        out.setdefault(r["student_id"], []).append(r)
    return out


def test_deterministic_for_a_seed(result, tmp_path):
    again = generate(N, 42, QM)
    assert again.rows == result.rows and again.groups == result.groups
    write_csv(result.rows, tmp_path / "a.csv")
    write_csv(again.rows, tmp_path / "b.csv")
    assert (tmp_path / "a.csv").read_bytes() == (tmp_path / "b.csv").read_bytes()
    assert generate(N, 43, QM).rows != result.rows


def test_student_does_not_depend_on_n(result):
    bigger = generate(N + 10, 42, QM)
    # groups are a permutation over n, so compare a student with the same group in both runs
    same = [s for s in range(N) if bigger.groups[s] == result.groups[s]]
    assert same
    s = same[0]
    assert by_student(bigger.rows)[s] == by_student(result.rows)[s]


def test_csv_schema(result, tmp_path):
    path = tmp_path / "synth.csv"
    write_csv(result.rows, path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",") == COLUMNS
    import csv
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(result.rows)
    for r in rows[:200]:
        assert len(json.loads(r["required_concept_ids"])) in (1, 2)
        assert len(json.loads(r["true_mastery"])) == 15


def test_row_values(result):
    students = by_student(result.rows)
    assert sorted(students) == list(range(N))
    assert {g: result.groups.count(g) for g in GROUPS} == {"low": N // 2, "high": N // 2}
    for sid, rows in students.items():
        assert 30 <= len(rows) <= 80
        assert [r["step"] for r in rows] == list(range(len(rows)))
        assert {r["group"] for r in rows} == {result.groups[sid]}
    for r in result.rows:
        c, req = r["concept_id"], r["required_concept_ids"]
        assert 0 <= c < 15 and req[0] == c and len(req) in (1, 2)
        if len(req) == 2:
            assert req[1] in QM.prerequisites[c]  # a direct prerequisite
        assert r["correct"] in (1, 0, -1)
        assert -1 <= r["difficulty_true"] <= 1
        assert r["difficulty_logged"] in (0.0, r["difficulty_true"])
        assert len(r["true_mastery"]) == 15 and all(0 <= m <= 1 for m in r["true_mastery"])
    n = len(result.rows)
    assert 0.05 < sum(r["correct"] == -1 for r in result.rows) / n < 0.15
    assert 0.1 < sum(r["difficulty_logged"] == 0.0 for r in result.rows) / n < 0.3


def test_steps_since_last_matches_the_engine_rule(result):
    """The logged value is what the engine derives from the verified history."""
    for rows in by_student(result.rows).values():
        verified = []
        for r in rows:
            assert r["steps_since_last"] == derive_steps_since_last(verified, r["concept_id"])
            if r["correct"] in (0, 1):
                verified.append(r)


def test_unverifiable_rows_do_not_change_latent_state(result):
    seen = 0
    for rows in by_student(result.rows).values():
        for prev, r in zip(rows, rows[1:]):
            if r["correct"] == -1:
                seen += 1
                assert r["true_mastery"] == prev["true_mastery"]
                assert r["true_bottleneck"] == -1
    assert seen > 50
    # verified rows do change it
    changed = sum(
        r["true_mastery"] != p["true_mastery"]
        for rows in by_student(result.rows).values() for p, r in zip(rows, rows[1:]) if r["correct"] != -1
    )
    assert changed > 0


def test_true_bottleneck_only_on_wrong_answers_and_in_candidates(result):
    for r in result.rows:
        if r["correct"] != 0:
            assert r["true_bottleneck"] == -1
            continue
        cands = {r["concept_id"], *r["required_concept_ids"]}
        for c in list(cands):
            cands.update(QM.prereqs_up_to(c, 2))
        assert r["true_bottleneck"] in cands


def test_true_bottleneck_is_the_lowest_true_mastery_candidate():
    """With learning and forgetting off, the logged state is the state at answer time."""
    frozen = replace(SynthConfig(), lr_correct=0.0, lr_wrong=0.0, forget=1.0)
    res = generate(30, 7, QM, frozen)
    wrong = [r for r in res.rows if r["correct"] == 0]
    assert wrong
    for r in wrong:
        cands = QM.candidate_ids(r["concept_id"], r["required_concept_ids"], 2)
        lowest = min(r["true_mastery"][c] for c in cands)
        assert r["true_mastery"][r["true_bottleneck"]] == lowest


def test_groups_start_from_different_beta_means():
    frozen = replace(SynthConfig(), lr_correct=0.0, lr_wrong=0.0, forget=1.0)
    res = generate(200, 3, QM, frozen)
    first = {g: [] for g in GROUPS}
    for rows in by_student(res.rows).values():
        first[rows[0]["group"]].append(np.mean(rows[0]["true_mastery"]))
    assert np.mean(first["low"]) < 0.4 < 0.6 < np.mean(first["high"])  # Beta(2,5) ~0.29, Beta(5,2) ~0.71


def test_folds_are_disjoint_cover_everyone_and_stratified(result):
    folds = make_folds(result.groups, 42)
    assert len(folds) == N_FOLDS
    flat = [i for f in folds for i in f]
    assert sorted(flat) == list(range(N)) and len(set(flat)) == N
    for g in GROUPS:
        in_group = [i for i, label in enumerate(result.groups) if label == g]
        sizes = [len(set(f) & set(in_group)) for f in folds]
        assert max(sizes) - min(sizes) <= 1
    assert make_folds(result.groups, 42) == folds
    assert make_folds(result.groups, 43) != folds


def test_folds_json(result, tmp_path):
    path = tmp_path / "folds.json"
    write_folds(result.groups, 42, path)
    doc = json.loads(path.read_text())
    assert doc["seed"] == 42 and doc["n_students"] == N and doc["n_folds"] == N_FOLDS
    assert doc["folds"] == make_folds(result.groups, 42)


def test_sanity_stats(result):
    s = sanity_stats(result)
    assert s["n_students"] == N and s["n_rows"] == len(result.rows)
    assert 0 <= s["prereq_bottleneck_fraction"] <= 1
    assert 0.3 < s["accuracy_verified"] < 0.8
    per_concept = s["rows_per_concept"]
    assert sorted(per_concept, key=int) == [str(c) for c in range(15)]
    assert sum(v["count"] for v in per_concept.values()) == s["n_rows"]
    assert abs(sum(v["pct"] for v in per_concept.values()) - 100) < 0.2
    assert set(s["prereq_bottleneck_fraction_by_group"]) == set(GROUPS)
    assert set(s["prereq_bottleneck_fraction_by_chapter"]) == {
        "Quadratic (0-4)", "Arithmetic progression (5-9)", "Coordinate geometry (10-14)"}
    assert all(0 <= v <= 1 for v in s["prereq_bottleneck_fraction_by_chapter"].values())
    assert set(s["acceptance"]) == {
        "min_concept_share_pct", "every_concept_at_least_3pct_of_rows", "prereq_bottleneck_fraction_at_least_15pct"}
    assert s["prereq_offset"] == 0.0
    json.dumps(s)


def test_sanity_plots_are_written(result, tmp_path):
    pytest.importorskip("matplotlib")
    from glasskt.synth import write_sanity
    write_sanity(result, tmp_path)
    names = {p.name for p in tmp_path.iterdir()}
    assert names == {"accuracy_vs_effective_mastery.png", "true_bottleneck_hist.png", "mastery_trajectories.png", "summary.json"}


def test_length_flag_fixes_the_sequence_length_and_the_default_is_unchanged(tmp_path):
    from glasskt.synth import main

    main(["--n", "12", "--length", "40", "--out-dir", str(tmp_path / "fixed")])
    main(["--n", "12", "--out-dir", str(tmp_path / "default")])
    import pandas as pd

    fixed = pd.read_csv(tmp_path / "fixed" / "synth_15c.csv")
    default = pd.read_csv(tmp_path / "default" / "synth_15c.csv")
    assert (fixed.groupby("student_id").size() == 40).all()
    lengths = default.groupby("student_id").size()
    assert lengths.min() >= 30 and lengths.max() <= 80 and lengths.nunique() > 1     # 30 to 80, drawn per student
    assert fixed.shape[0] == 12 * 40
    # the default dataset is exactly what generate() gives without the flag
    assert len(default) == len(generate(12, 42, QM).rows)

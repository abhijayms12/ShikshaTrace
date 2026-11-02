import json
import warnings
from pathlib import Path

import pytest

from glasskt import MockGlassKTEngine, QMatrixError, load_qmatrix
from glasskt.qmatrix import DEFAULT_QMATRIX_PATH, QMatrixWarning, find_redundant_edges, parse_qmatrix, qmatrix_sha256

PLACEHOLDER = Path(__file__).parent / "fixtures" / "q_matrix_placeholder.json"
PLACEHOLDER_EDGES = {1: [0], 2: [0, 1], 3: [0], 4: [0, 3], 6: [5], 7: [5, 6], 8: [7], 9: [5, 7], 11: [10], 12: [14], 13: [12]}
REAL_EDGES = {1: [0], 2: [0, 1], 3: [0], 4: [0, 3], 6: [5], 7: [5, 6], 8: [6, 7], 9: [7, 8],
              11: [10], 12: [10], 13: [12], 14: [10, 12]}
REAL_REDUNDANT = [(0, 2), (0, 4), (5, 7), (6, 8), (7, 9), (10, 14)]


@pytest.fixture(autouse=True)
def no_env(monkeypatch):
    monkeypatch.delenv("SHIKSHA_QMATRIX", raising=False)


def doc(edges=PLACEHOLDER_EDGES, **overrides):
    rows = [{"id": i, "prerequisites": edges.get(i, [])} for i in range(15)]
    for i, prereqs in overrides.items():
        rows[int(i.removeprefix("c"))]["prerequisites"] = prereqs
    return {"concepts": rows}


def test_default_is_the_repo_root_member3_file():
    assert DEFAULT_QMATRIX_PATH.parts[-2:] == ("data", "q_matrix.json") and DEFAULT_QMATRIX_PATH.is_file()
    with pytest.warns(QMatrixWarning):
        qm = load_qmatrix()
    assert qm.placeholder is False
    assert qm.prerequisites == {i: REAL_EDGES.get(i, []) for i in range(15)}
    assert qm.redundant_edges == REAL_REDUNDANT


def test_placeholder_fixture_matches_spec():
    with pytest.warns(QMatrixWarning):
        qm = load_qmatrix(PLACEHOLDER)
    assert qm.placeholder is True
    assert qm.prerequisites == {i: PLACEHOLDER_EDGES.get(i, []) for i in range(15)}


def test_prereqs_up_to_depth_on_the_real_matrix():
    with pytest.warns(QMatrixWarning):
        qm = load_qmatrix()
    assert qm.prereqs_up_to(8, depth=1) == [6, 7]
    assert qm.prereqs_up_to(8) == [5, 6, 7]  # default depth 2: 5 is two levels up through 6 or 7
    assert qm.prereqs_up_to(9) == [5, 6, 7, 8]
    assert qm.prereqs_up_to(14) == [10, 12]
    assert qm.prereqs_up_to(0) == [] and qm.prereqs_up_to(2, depth=0) == []
    assert qm.prereq_depths(2) == {0: 1, 1: 1}  # depth is the shortest path, so a listed edge is level 1
    assert qm.prereq_depths(8) == {6: 1, 7: 1, 5: 2}
    assert qm.candidate_ids(8, [8, 7]) == [8, 7, 5, 6]


def test_redundant_edges_warn_but_load():
    with pytest.warns(QMatrixWarning, match="0->2, 0->4"):
        qm = parse_qmatrix(doc())
    assert qm.prerequisites[2] == [0, 1]  # kept as given
    assert find_redundant_edges({i: [] for i in range(15)} | {1: [0], 2: [1]}) == []
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a matrix with no redundant edges is silent
        parse_qmatrix(doc(edges={1: [0], 2: [1]}))


def test_rejects_cycle():
    with pytest.raises(QMatrixError, match="cycle"):
        parse_qmatrix(doc(edges={}, c0=[2], c2=[0]))


def test_rejects_self_loop_and_bad_ids():
    with pytest.raises(QMatrixError, match="itself"):
        parse_qmatrix(doc(edges={}, c3=[3]))
    with pytest.raises(QMatrixError, match="invalid prerequisite"):
        parse_qmatrix(doc(edges={}, c3=[15]))
    bad = doc(edges={})
    bad["concepts"].pop()
    with pytest.raises(QMatrixError, match="0..14"):
        parse_qmatrix(bad)


def test_path_resolution_order(tmp_path, monkeypatch):
    env_file, arg_file = tmp_path / "env.json", tmp_path / "arg.json"
    env_file.write_text(json.dumps(doc(edges={}, c2=[1])))
    arg_file.write_text(json.dumps(doc(edges={}, c3=[2])))

    assert qmatrix_sha256() == qmatrix_sha256(DEFAULT_QMATRIX_PATH)  # no env, no argument: the repo-root file
    monkeypatch.setenv("SHIKSHA_QMATRIX", str(env_file))
    assert load_qmatrix().prerequisites[2] == [1]  # env beats the default
    assert load_qmatrix(arg_file).prerequisites[3] == [2]  # argument beats env
    assert load_qmatrix(arg_file).prerequisites[2] == []
    assert MockGlassKTEngine(q_matrix_path=arg_file).qmatrix.prerequisites[3] == [2]


def test_missing_file_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="SHIKSHA_QMATRIX"):
        load_qmatrix(tmp_path / "nope.json")

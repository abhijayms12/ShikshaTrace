import json

import pytest

from glasskt import MockGlassKTEngine, QMatrixError, load_qmatrix
from glasskt.qmatrix import parse_qmatrix

EDGES = {1: [0], 2: [0, 1], 3: [0], 4: [0, 3], 6: [5], 7: [5, 6], 8: [7], 9: [5, 7], 11: [10], 12: [14], 13: [12]}


def doc(**overrides):
    rows = [{"id": i, "prerequisites": EDGES.get(i, [])} for i in range(15)]
    for i, prereqs in overrides.items():
        rows[int(i.removeprefix("c"))]["prerequisites"] = prereqs
    return {"concepts": rows}


def test_bundled_placeholder_matches_spec():
    qm = load_qmatrix()
    assert qm.placeholder is True
    assert qm.prerequisites == {i: EDGES.get(i, []) for i in range(15)}


def test_prereqs_up_to_depth():
    qm = load_qmatrix()
    assert qm.prereqs_up_to(8, depth=1) == [7]
    assert qm.prereqs_up_to(8) == [5, 6, 7]  # default depth 2
    assert qm.prereqs_up_to(8, depth=3) == [5, 6, 7]
    assert qm.prereqs_up_to(13) == [12, 14]
    assert qm.prereqs_up_to(0) == []
    assert qm.prereqs_up_to(2, depth=0) == []


def test_rejects_cycle():
    with pytest.raises(QMatrixError, match="cycle"):
        parse_qmatrix(doc(c0=[2]))


def test_rejects_self_loop_and_bad_ids():
    with pytest.raises(QMatrixError, match="itself"):
        parse_qmatrix(doc(c3=[3]))
    with pytest.raises(QMatrixError, match="invalid prerequisite"):
        parse_qmatrix(doc(c3=[15]))
    bad = doc()
    bad["concepts"].pop()
    with pytest.raises(QMatrixError, match="0..14"):
        parse_qmatrix(bad)


def test_path_resolution_order(tmp_path, monkeypatch):
    env_doc, arg_doc = doc(c2=[]), doc(c3=[])
    env_file, arg_file = tmp_path / "env.json", tmp_path / "arg.json"
    env_file.write_text(json.dumps(env_doc))
    arg_file.write_text(json.dumps(arg_doc))

    monkeypatch.setenv("SHIKSHA_QMATRIX", str(env_file))
    assert load_qmatrix().prerequisites[2] == []  # env beats bundled
    assert load_qmatrix(arg_file).prerequisites[3] == []  # argument beats env
    assert load_qmatrix(arg_file).prerequisites[2] == [0, 1]
    assert MockGlassKTEngine(q_matrix_path=arg_file).qmatrix.prerequisites[3] == []

"""The 15 locked concepts (IDs 0-14) plus helpers to read data/q_matrix.json."""
import json
from functools import lru_cache
from pathlib import Path

CONCEPTS = [
    (0, "QUAD_STD_FORM"),
    (1, "QUAD_SIGN_RULES"),
    (2, "QUAD_FACTORIZATION"),
    (3, "QUAD_DISCRIMINANT"),
    (4, "QUAD_FORMULA"),
    (5, "AP_COMMON_DIFF"),
    (6, "AP_NEG_FRAC_DIFF"),
    (7, "AP_NTH_TERM"),
    (8, "AP_FIND_N"),
    (9, "AP_SUM_FORMULA"),
    (10, "COORD_DISTANCE"),
    (11, "COORD_COLLINEARITY"),
    (12, "COORD_SECTION_PAIRING"),
    (13, "COORD_FIND_RATIO"),
    (14, "COORD_MIDPOINT"),
]

CONCEPT_NAMES = {cid: name for cid, name in CONCEPTS}
CONCEPT_IDS = {name: cid for cid, name in CONCEPTS}

Q_MATRIX_PATH = Path(__file__).resolve().parent.parent / "data" / "q_matrix.json"


def concept_name(concept_id: int) -> str:
    return CONCEPT_NAMES[concept_id]


@lru_cache(maxsize=1)
def load_q_matrix() -> dict:
    """Returns {concept_id: {name, prerequisites, common_misconception, ...}}."""
    with open(Q_MATRIX_PATH, encoding="utf-8") as f:
        data = json.load(f)
    return {c["id"]: c for c in data["concepts"]}


def get_concept(concept_id: int) -> dict:
    return load_q_matrix()[concept_id]


def get_prerequisites(concept_id: int) -> list[int]:
    return list(get_concept(concept_id)["prerequisites"])


def with_prerequisites(concept_ids: list[int], depth: int = 2) -> list[int]:
    """The concepts plus their prerequisites up to `depth` levels up the graph.
    Order: the given concepts first, then deeper prerequisites."""
    seen: list[int] = []
    frontier = list(concept_ids)
    for _ in range(depth + 1):
        next_frontier: list[int] = []
        for cid in frontier:
            if cid not in seen:
                seen.append(cid)
                next_frontier.extend(get_prerequisites(cid))
        frontier = next_frontier
    return seen

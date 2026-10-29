"""Q-Matrix loading, validation and prerequisite lookup."""
from __future__ import annotations

import hashlib
import json
import os
from importlib import resources
from pathlib import Path

from .constants import CONCEPT_NAMES, N_CONCEPTS, QMATRIX_ENV_VAR


class QMatrixError(ValueError):
    """The Q-Matrix file is malformed."""


class QMatrix:
    def __init__(self, prerequisites: dict[int, list[int]], placeholder: bool = False):
        self.prerequisites = prerequisites
        self.placeholder = placeholder

    def prereqs_up_to(self, concept_id: int, depth: int = 2) -> list[int]:
        """Prerequisites of `concept_id` up to `depth` levels up the graph.

        Excludes `concept_id` itself. Sorted, no duplicates.
        """
        if concept_id not in self.prerequisites:
            raise KeyError(f"unknown concept id {concept_id}")
        found: set[int] = set()
        frontier = [concept_id]
        for _ in range(depth):
            frontier = [p for c in frontier for p in self.prerequisites[c]]
            found.update(frontier)
        found.discard(concept_id)
        return sorted(found)

    def prereq_depths(self, concept_id: int, depth: int = 2) -> dict[int, int]:
        """{prerequisite id: level} up to `depth` levels. Level 1 is a direct prerequisite;
        a concept reachable at several levels gets the shortest one."""
        if concept_id not in self.prerequisites:
            raise KeyError(f"unknown concept id {concept_id}")
        levels: dict[int, int] = {}
        frontier = [concept_id]
        for level in range(1, depth + 1):
            frontier = [p for c in frontier for p in self.prerequisites[c]]
            for p in frontier:
                if p != concept_id:
                    levels.setdefault(p, level)
        return levels

    def candidate_ids(self, concept_id: int, required_concept_ids: list[int] | tuple[int, ...] = (), depth: int = 2) -> list[int]:
        """concept_id, the required concepts, then their prerequisites up to `depth` levels.

        Order matters only for ties: the asked concept first, then required, then the rest.
        """
        seeds = list(dict.fromkeys([concept_id, *required_concept_ids]))
        prereqs = {p for c in seeds for p in self.prereqs_up_to(c, depth)}
        return seeds + sorted(prereqs - set(seeds))


def qmatrix_sha256(q_matrix_path: str | os.PathLike | None = None) -> str:
    """SHA-256 of the Q-Matrix file that `load_qmatrix` would read (same path rules)."""
    path = q_matrix_path if q_matrix_path is not None else os.environ.get(QMATRIX_ENV_VAR) or None
    if path is None:
        data = resources.files("glasskt").joinpath("data/q_matrix_placeholder.json").read_bytes()
    else:
        data = Path(path).read_bytes()
    return hashlib.sha256(data).hexdigest()


def load_qmatrix(q_matrix_path: str | os.PathLike | None = None) -> QMatrix:
    """Load from the argument, else env SHIKSHA_QMATRIX, else the bundled placeholder."""
    path = q_matrix_path if q_matrix_path is not None else os.environ.get(QMATRIX_ENV_VAR) or None
    if path is None:
        text = resources.files("glasskt").joinpath("data/q_matrix_placeholder.json").read_text(encoding="utf-8")
    else:
        text = Path(path).read_text(encoding="utf-8")
    return parse_qmatrix(json.loads(text))


def parse_qmatrix(data: dict) -> QMatrix:
    try:
        rows = data["concepts"]
        ids = [row["id"] for row in rows]
    except (KeyError, TypeError) as exc:
        raise QMatrixError("Q-Matrix must be an object with a 'concepts' list of {id, ...} rows") from exc

    if not all(isinstance(i, int) for i in ids) or sorted(ids) != list(range(N_CONCEPTS)):
        raise QMatrixError(f"concept ids must be exactly 0..{N_CONCEPTS - 1}, got {ids}")

    prerequisites: dict[int, list[int]] = {}
    for row in rows:
        cid = row["id"]
        if "name" in row and row["name"] != CONCEPT_NAMES[cid]:
            raise QMatrixError(f"concept {cid} is named {row['name']!r}, expected {CONCEPT_NAMES[cid]!r}")
        prereqs = list(row.get("prerequisites", []))
        for p in prereqs:
            if not isinstance(p, int) or not 0 <= p < N_CONCEPTS:
                raise QMatrixError(f"concept {cid} has invalid prerequisite {p!r}")
            if p == cid:
                raise QMatrixError(f"concept {cid} lists itself as a prerequisite")
        prerequisites[cid] = prereqs

    _check_acyclic(prerequisites)
    return QMatrix(prerequisites, placeholder=bool(data.get("placeholder", False)))


def _check_acyclic(prerequisites: dict[int, list[int]]) -> None:
    state: dict[int, int] = {}  # 1 = on the current path, 2 = done

    def visit(node: int, path: list[int]) -> None:
        if state.get(node) == 2:
            return
        if state.get(node) == 1:
            raise QMatrixError(f"prerequisite cycle: {path[path.index(node):] + [node]}")
        state[node] = 1
        for p in prerequisites[node]:
            visit(p, path + [node])
        state[node] = 2

    for cid in prerequisites:
        visit(cid, [])

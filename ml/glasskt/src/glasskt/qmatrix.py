"""Q-Matrix loading, validation and prerequisite lookup."""
from __future__ import annotations

import hashlib
import json
import os
import warnings
from pathlib import Path

from .constants import CONCEPT_NAMES, N_CONCEPTS, QMATRIX_ENV_VAR

# Member 3's Q-Matrix at the repo root: src/glasskt/qmatrix.py -> ml/glasskt -> ml -> repo root.
DEFAULT_QMATRIX_PATH = Path(__file__).resolve().parents[4] / "data" / "q_matrix.json"


class QMatrixError(ValueError):
    """The Q-Matrix file is malformed."""


class QMatrixWarning(UserWarning):
    """The Q-Matrix loads, but something in it deserves a look (for example redundant edges)."""


class QMatrix:
    def __init__(self, prerequisites: dict[int, list[int]], placeholder: bool = False,
                 redundant_edges: list[tuple[int, int]] | None = None):
        self.prerequisites = prerequisites
        self.placeholder = placeholder
        # (prerequisite, concept) edges that are also implied through another listed prerequisite
        self.redundant_edges = redundant_edges or []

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


def resolve_qmatrix_path(q_matrix_path: str | os.PathLike | None = None) -> Path:
    """The argument, else env SHIKSHA_QMATRIX, else the repo-root data/q_matrix.json."""
    path = q_matrix_path if q_matrix_path is not None else os.environ.get(QMATRIX_ENV_VAR) or None
    path = Path(path) if path is not None else DEFAULT_QMATRIX_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Q-Matrix not found: {path} (pass q_matrix_path or set {QMATRIX_ENV_VAR})")
    return path


def qmatrix_sha256(q_matrix_path: str | os.PathLike | None = None) -> str:
    """SHA-256 of the Q-Matrix file that `load_qmatrix` would read (same path rules)."""
    return hashlib.sha256(resolve_qmatrix_path(q_matrix_path).read_bytes()).hexdigest()


def load_qmatrix(q_matrix_path: str | os.PathLike | None = None) -> QMatrix:
    """Load from the argument, else env SHIKSHA_QMATRIX, else the repo-root data/q_matrix.json."""
    return parse_qmatrix(json.loads(resolve_qmatrix_path(q_matrix_path).read_text(encoding="utf-8")))


def find_redundant_edges(prerequisites: dict[int, list[int]]) -> list[tuple[int, int]]:
    """(prerequisite, concept) edges where the prerequisite is also an ancestor of another listed
    prerequisite of the same concept. Member 3 lists these on purpose as direct dependencies, so
    they are reported, not rejected."""
    def ancestors(c: int) -> set[int]:
        out: set[int] = set()
        for p in prerequisites[c]:
            out.add(p)
            out |= ancestors(p)
        return out

    return sorted((p, c) for c in prerequisites for p in prerequisites[c]
                  if any(q != p and p in ancestors(q) for q in prerequisites[c]))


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
    redundant = find_redundant_edges(prerequisites)
    if redundant:
        edges = ", ".join(f"{p}->{c}" for p, c in redundant)
        warnings.warn(f"Q-Matrix lists transitively redundant prerequisite edges (kept as direct dependencies): {edges}",
                      QMatrixWarning, stacklevel=2)
    return QMatrix(prerequisites, placeholder=bool(data.get("placeholder", False)), redundant_edges=redundant)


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

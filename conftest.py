"""Shared pytest setup: repo root on sys.path and a fresh API client per test."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture
def client(monkeypatch):
    for var in ("USE_REAL_EVALUATOR", "USE_REAL_GLASSKT", "USE_REAL_PATHFORGE", "DEMO_MODE", "REDIS_URL"):
        monkeypatch.delenv(var, raising=False)
    from fastapi.testclient import TestClient

    from backend.app.main import create_app

    return TestClient(create_app())  # new app = new in-memory store


EXAMPLE_1 = (
    "Stuck on NCERT Ex 7.2 Q4 (section formula). I wrote x = (k(-3) + 1(6)) / (k+1) = -1 "
    "and k comes out negative. Is the textbook answer wrong?"
)
EXAMPLE_2 = (
    "AP samajh nahi aa raha 😭 Which term of 21, 18, 15... is -81? "
    "Give me full solution fast, homework due"
)


@pytest.fixture
def example_1():
    return EXAMPLE_1


@pytest.fixture
def example_2():
    return EXAMPLE_2

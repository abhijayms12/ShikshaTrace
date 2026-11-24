"""Unit tests for Google OAuth 2.0 + HS256 JWT authentication and student isolation."""
from fastapi.testclient import TestClient
import pytest

from backend.app.auth import (
    create_jwt,
    create_oauth_state,
    derive_student_id,
    verify_jwt,
    verify_oauth_state,
)
from backend.app.main import create_app


def _make_client(monkeypatch, **env_overrides) -> TestClient:
    defaults = {
        "USE_REAL_EVALUATOR": "false",
        "USE_REAL_GLASSKT": "false",
        "USE_REAL_PATHFORGE": "false",
        "DEMO_MODE": "false",
        "REDIS_URL": "",
        "GOOGLE_CLIENT_ID": "",
        "GOOGLE_CLIENT_SECRET": "",
        "JWT_SECRET": "test-secret-key-12345",
        "OAUTH_REQUIRED": "false",
    }
    defaults.update(env_overrides)
    for k, v in defaults.items():
        monkeypatch.setenv(k, v)
    return TestClient(create_app())


def test_jwt_roundtrip_and_tamper():
    token = create_jwt({"purpose": "session", "student_id": "g_12345"}, secret="mysecret", expires_in=60)
    payload = verify_jwt(token, "mysecret")
    assert payload["student_id"] == "g_12345"

    with pytest.raises(ValueError):
        verify_jwt(token, "wrong-secret")

    expired = create_jwt({"purpose": "session", "student_id": "g_12345"}, secret="mysecret", expires_in=-5)
    with pytest.raises(ValueError):
        verify_jwt(expired, "mysecret")


def test_oauth_state_roundtrip():
    state = create_oauth_state("state-secret", return_to="http://localhost:5173")
    decoded = verify_oauth_state(state, "state-secret")
    assert decoded["purpose"] == "oauth_state"
    assert decoded["return_to"] == "http://localhost:5173"


def test_derive_student_id_contract_safe():
    sid = derive_student_id("108492837465192837465")
    assert sid.startswith("g_")
    assert len(sid) <= 64


def test_auth_status_and_login_unconfigured(monkeypatch):
    client = _make_client(monkeypatch)
    r = client.get("/api/v1/auth/status")
    assert r.status_code == 200
    assert r.json() == {"provider": "google", "oauth_configured": False, "oauth_required": False}

    login = client.get("/api/v1/auth/google/login", follow_redirects=False)
    assert login.status_code == 503


def test_auth_login_redirect_when_configured(monkeypatch):
    client = _make_client(
        monkeypatch,
        GOOGLE_CLIENT_ID="fake-client-id.apps.googleusercontent.com",
        GOOGLE_CLIENT_SECRET="fake-secret",
    )
    r = client.get("/api/v1/auth/status")
    assert r.json()["oauth_configured"] is True

    login = client.get("/api/v1/auth/google/login", follow_redirects=False)
    assert login.status_code == 302
    loc = login.headers["location"]
    assert loc.startswith("https://accounts.google.com/o/oauth2/v2/auth?")
    assert "client_id=fake-client-id.apps.googleusercontent.com" in loc
    assert "state=" in loc


def test_authenticated_user_isolation_and_me(monkeypatch):
    client = _make_client(monkeypatch)
    token = create_jwt(
        {
            "purpose": "session",
            "student_id": "g_aarav_01",
            "email": "aarav@school.edu",
            "name": "Aarav",
        },
        secret="test-secret-key-12345",
    )
    headers = {"Authorization": f"Bearer {token}"}

    me = client.get("/api/v1/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["authenticated"] is True
    assert me.json()["student_id"] == "g_aarav_01"

    # Own profile is allowed
    own = client.get("/api/v1/student/g_aarav_01/profile", headers=headers)
    assert own.status_code == 200

    # Another student's profile is forbidden
    other = client.get("/api/v1/student/stu_999/profile", headers=headers)
    assert other.status_code == 403

    # evaluate-prompt overrides spoofed student_id with authenticated user's student_id
    ev = client.post(
        "/api/v1/evaluate-prompt",
        headers=headers,
        json={"student_id": "stu_999", "current_prompt": "How do I solve x^2 - 5x + 6 = 0?"},
    )
    assert ev.status_code == 200
    own_after = client.get("/api/v1/student/g_aarav_01/profile", headers=headers).json()
    assert len(own_after["history"]) == 1


def test_oauth_required_blocks_unauthenticated(monkeypatch):
    client = _make_client(monkeypatch, OAUTH_REQUIRED="true")
    r = client.get("/api/v1/student/stu_101/profile")
    assert r.status_code == 401

    r2 = client.post(
        "/api/v1/evaluate-prompt",
        json={"student_id": "stu_101", "current_prompt": "Hello"},
    )
    assert r2.status_code == 401

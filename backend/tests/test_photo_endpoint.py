"""Unit tests for POST /api/v1/evaluate-image and vision math transcription."""
import base64

from fastapi.testclient import TestClient

from backend.app.auth import create_jwt
from backend.app.main import create_app
from backend.app.routers import evaluate as evaluate_router

# Valid minimal 1x1 PNG encoded as base64 data URL
TINY_PNG_B64 = base64.b64encode(
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
).decode("ascii")
TINY_PNG_DATA_URL = f"data:image/png;base64,{TINY_PNG_B64}"


def _make_client(monkeypatch, **env_overrides) -> TestClient:
    defaults = {
        "USE_REAL_EVALUATOR": "false",
        "USE_REAL_GLASSKT": "false",
        "USE_REAL_PATHFORGE": "false",
        "DEMO_MODE": "false",
        "REDIS_URL": "",
        "JWT_SECRET": "photo-test-secret",
        "OAUTH_REQUIRED": "false",
    }
    defaults.update(env_overrides)
    for k, v in defaults.items():
        monkeypatch.setenv(k, v)
    return TestClient(create_app())


def test_evaluate_image_rejects_invalid_data_url(monkeypatch):
    client = _make_client(monkeypatch)
    r = client.post(
        "/api/v1/evaluate-image",
        json={"student_id": "stu_101", "image_data_url": "not-a-valid-image-data-url-at-all-123456"},
    )
    assert r.status_code == 400


def test_evaluate_image_rejects_unsupported_mime(monkeypatch):
    client = _make_client(monkeypatch)
    r = client.post(
        "/api/v1/evaluate-image",
        json={"student_id": "stu_101", "image_data_url": f"data:image/svg+xml;base64,{TINY_PNG_B64}"},
    )
    assert r.status_code == 400


def test_evaluate_image_end_to_end_with_mocked_vision(monkeypatch):
    client = _make_client(monkeypatch)
    monkeypatch.setattr(
        evaluate_router,
        "extract_math_from_image",
        lambda image_data_url, caption="", settings=None: {
            "extracted_text": "x^2 - 5x + 6 = 0 => (x - 2)(x - 3) = 0",
            "provider": "gemini",
            "model": "gemini-2.5-flash",
        },
    )

    r = client.post(
        "/api/v1/evaluate-image",
        json={
            "student_id": "stu_photo",
            "image_data_url": TINY_PNG_DATA_URL,
            "caption": "Is my factorization right?",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["extracted_text"] == "x^2 - 5x + 6 = 0 => (x - 2)(x - 3) = 0"
    assert body["vision_provider"] == "gemini"
    assert len(body["updated_mastery_vector"]) == 15
    assert body["xp_awarded"] >= 5

    # Verify history recorded for stu_photo
    prof = client.get("/api/v1/student/stu_photo/profile").json()
    assert len(prof["history"]) == 1
    assert "[From uploaded photo]" in prof["history"][0]["prompt"]


def test_evaluate_image_binds_authenticated_student_id(monkeypatch):
    client = _make_client(monkeypatch, OAUTH_REQUIRED="true")
    monkeypatch.setattr(
        evaluate_router,
        "extract_math_from_image",
        lambda image_data_url, caption="", settings=None: {
            "extracted_text": "d = 7 - 3 = 4",
            "provider": "gemini",
            "model": "gemini-2.5-flash",
        },
    )

    # Unauthenticated blocked when OAUTH_REQUIRED=true
    unauth = client.post(
        "/api/v1/evaluate-image",
        json={"student_id": "stu_101", "image_data_url": TINY_PNG_DATA_URL},
    )
    assert unauth.status_code == 401

    token = create_jwt(
        {"purpose": "session", "student_id": "g_photo_user", "email": "u@school.edu"},
        secret="photo-test-secret",
    )
    r = client.post(
        "/api/v1/evaluate-image",
        headers={"Authorization": f"Bearer {token}"},
        json={"student_id": "stu_spoofed", "image_data_url": TINY_PNG_DATA_URL},
    )
    assert r.status_code == 200
    prof = client.get(
        "/api/v1/student/g_photo_user/profile",
        headers={"Authorization": f"Bearer {token}"},
    ).json()
    assert len(prof["history"]) == 1

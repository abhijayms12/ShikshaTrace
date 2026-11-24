"""Google OAuth 2.0 + HS256 JWT utilities for ShikshaTrace.

Uses Python standard-library cryptography primitives (hmac + sha256) so no
external JWT C-extension dependencies are required.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets
import time
from typing import Any

from fastapi import Depends, HTTPException, Request, status

from backend.app.config import Settings, get_settings

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://www.googleapis.com/oauth2/v3/userinfo"


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def create_jwt(payload: dict[str, Any], secret: str, expires_in: int = 86400) -> str:
    """Create a signed HS256 JWT."""
    now = int(time.time())
    body = {**payload, "iat": now, "exp": now + expires_in}
    header = {"alg": "HS256", "typ": "JWT"}
    h_seg = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_seg = _b64url_encode(json.dumps(body, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_seg}.{p_seg}".encode("ascii")
    sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{h_seg}.{p_seg}.{_b64url_encode(sig)}"


def verify_jwt(token: str, secret: str) -> dict[str, Any]:
    """Verify an HS256 JWT and return its decoded payload, or raise ValueError."""
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Malformed JWT")
    h_seg, p_seg, s_seg = parts
    signing_input = f"{h_seg}.{p_seg}".encode("ascii")
    expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    actual_sig = _b64url_decode(s_seg)
    if not hmac.compare_digest(expected_sig, actual_sig):
        raise ValueError("Invalid token signature")
    payload = json.loads(_b64url_decode(p_seg).decode("utf-8"))
    if int(payload.get("exp", 0)) < int(time.time()):
        raise ValueError("Token expired")
    return payload


def create_oauth_state(secret: str, return_to: str = "") -> str:
    """Create a short-lived signed state token for OAuth CSRF protection."""
    return create_jwt(
        {"purpose": "oauth_state", "nonce": secrets.token_urlsafe(12), "return_to": return_to},
        secret=secret,
        expires_in=600,
    )


def verify_oauth_state(state: str, secret: str) -> dict[str, Any]:
    """Verify OAuth CSRF state token."""
    payload = verify_jwt(state, secret)
    if payload.get("purpose") != "oauth_state":
        raise ValueError("Invalid state purpose")
    return payload


def derive_student_id(google_sub: str) -> str:
    """Convert a Google 'sub' claim into a contract-safe student_id (^[A-Za-z0-9_-]{1,64}$)."""
    cleaned = re.sub(r"[^A-Za-z0-9_\-]", "", google_sub or "")
    if not cleaned:
        cleaned = hashlib.sha256((google_sub or "anon").encode("utf-8")).hexdigest()[:16]
    return f"g_{cleaned[:24]}"


def extract_bearer_token(request: Request) -> str | None:
    """Read Bearer token from Authorization header, if present."""
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        return token or None
    return None


def get_optional_user(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> dict[str, Any] | None:
    """Return authenticated user dict if valid Bearer JWT is sent.

    - If a Bearer token is present and invalid/expired -> 401.
    - If no token is present and OAUTH_REQUIRED=true -> 401.
    - If no token is present and OAUTH_REQUIRED=false -> returns None (guest/test mode).
    """
    token = extract_bearer_token(request)
    if not token:
        if settings.oauth_required:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required. Sign in with Google OAuth.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return None

    try:
        payload = verify_jwt(token, settings.jwt_secret)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired token: {exc}",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    if payload.get("purpose") != "session" or not payload.get("student_id"):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid session token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return payload


def require_user(
    user: dict[str, Any] | None = Depends(get_optional_user),
) -> dict[str, Any]:
    """Strictly require an authenticated user regardless of OAUTH_REQUIRED."""
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user

"""OAuth 2.0 (Google) authentication routes for ShikshaTrace."""
from __future__ import annotations

from urllib.parse import urlencode

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

from backend.app.auth import (
    GOOGLE_AUTH_URL,
    GOOGLE_TOKEN_URL,
    GOOGLE_USERINFO_URL,
    create_jwt,
    create_oauth_state,
    derive_student_id,
    get_optional_user,
    verify_oauth_state,
)
from backend.app.config import Settings, get_settings

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


class AuthStatusResponse(BaseModel):
    provider: str = "google"
    oauth_configured: bool
    oauth_required: bool


class AuthUserResponse(BaseModel):
    authenticated: bool
    student_id: str | None = None
    email: str | None = None
    name: str | None = None
    picture: str | None = None


@router.get("/status", response_model=AuthStatusResponse)
def auth_status(settings: Settings = Depends(get_settings)) -> AuthStatusResponse:
    """Report whether Google OAuth credentials are configured and whether login is mandatory."""
    return AuthStatusResponse(
        oauth_configured=settings.oauth_configured,
        oauth_required=settings.oauth_required,
    )


@router.get("/me", response_model=AuthUserResponse)
def auth_me(user: dict | None = Depends(get_optional_user)) -> AuthUserResponse:
    """Return the currently authenticated student's profile from their Bearer JWT."""
    if not user:
        return AuthUserResponse(authenticated=False)
    return AuthUserResponse(
        authenticated=True,
        student_id=user.get("student_id"),
        email=user.get("email"),
        name=user.get("name"),
        picture=user.get("picture"),
    )


@router.get("/google/login")
def google_login(
    request: Request,
    return_to: str = Query(default="", max_length=256),
    settings: Settings = Depends(get_settings),
) -> RedirectResponse:
    """Redirect browser to Google OAuth 2.0 consent screen."""
    if not settings.oauth_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Google OAuth is not configured. Set GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET in .env.",
        )

    redirect_uri = settings.google_redirect_uri or str(request.url_for("google_callback"))
    state = create_oauth_state(settings.jwt_secret, return_to=return_to or settings.frontend_url)
    params = urlencode(
        {
            "client_id": settings.google_client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": "openid email profile",
            "state": state,
            "access_type": "online",
            "prompt": "select_account",
        }
    )
    return RedirectResponse(url=f"{GOOGLE_AUTH_URL}?{params}", status_code=302)


@router.get("/google/callback", name="google_callback")
async def google_callback(
    request: Request,
    code: str | None = Query(default=None),
    state: str | None = Query(default=None),
    error: str | None = Query(default=None),
    settings: Settings = Depends(get_settings),
) -> RedirectResponse:
    """Handle Google OAuth callback, exchange code for userinfo, mint JWT, and redirect to Dashboard."""
    fallback_target = settings.frontend_url.rstrip("/")

    if error:
        return RedirectResponse(url=f"{fallback_target}/#auth_error={error}", status_code=302)
    if not code or not state:
        raise HTTPException(status_code=400, detail="Missing 'code' or 'state' query parameter.")
    if not settings.oauth_configured:
        raise HTTPException(status_code=503, detail="Google OAuth is not configured.")

    try:
        state_data = verify_oauth_state(state, settings.jwt_secret)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid OAuth state: {exc}") from exc

    target_url = (state_data.get("return_to") or fallback_target).rstrip("/")
    redirect_uri = settings.google_redirect_uri or str(request.url_for("google_callback"))

    async with httpx.AsyncClient(timeout=15.0) as client:
        token_resp = await client.post(
            GOOGLE_TOKEN_URL,
            data={
                "code": code,
                "client_id": settings.google_client_id,
                "client_secret": settings.google_client_secret,
                "redirect_uri": redirect_uri,
                "grant_type": "authorization_code",
            },
        )
        if token_resp.status_code != 200:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Failed to exchange Google authorization code for token.",
            )
        token_data = token_resp.json()
        access_token = token_data.get("access_token")
        if not access_token:
            raise HTTPException(status_code=502, detail="Google token response missing access_token.")

        userinfo_resp = await client.get(
            GOOGLE_USERINFO_URL,
            headers={"Authorization": f"Bearer {access_token}"},
        )
        if userinfo_resp.status_code != 200:
            raise HTTPException(status_code=502, detail="Failed to fetch Google user profile.")
        userinfo = userinfo_resp.json()

    google_sub = str(userinfo.get("sub", ""))
    student_id = derive_student_id(google_sub)

    # Persist Google OAuth identity (email, display_name, avatar_url) to the database
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is not None and hasattr(pipeline.store, "upsert_student_identity"):
        pipeline.store.upsert_student_identity(
            student_id=student_id,
            email=userinfo.get("email", ""),
            display_name=userinfo.get("name", "Student"),
            avatar_url=userinfo.get("picture", ""),
            auth_provider="google",
        )

    session_jwt = create_jwt(
        {
            "purpose": "session",
            "sub": google_sub,
            "student_id": student_id,
            "email": userinfo.get("email", ""),
            "name": userinfo.get("name", "Student"),
            "picture": userinfo.get("picture", ""),
        },
        secret=settings.jwt_secret,
        expires_in=settings.jwt_expire_seconds,
    )
    # Pass token in URL fragment (#token=...) so it is never sent to servers or logged in proxies
    return RedirectResponse(url=f"{target_url}/#token={session_jwt}", status_code=302)


@router.post("/logout")
def auth_logout() -> dict[str, str]:
    """Stateless logout acknowledgement (client clears stored Bearer token)."""
    return {"status": "logged_out"}

"""Self-hosted OAuth 2.1 + PKCE + Dynamic Client Registration bridge for ChatGPT MCP.

Bridges ChatGPT's MCP OAuth 2.1 flow directly to Google OAuth 2.0 and mints
the exact same HS256 JWT (`student_id = g_<google_sub>`) used by FastAPI and
the React Dashboard — guaranteeing 100% unified, tamper-proof per-student
isolation across ChatGPT, FastAPI, Supabase, and the Dashboard.
"""
from __future__ import annotations

import json
import logging
import secrets
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx
from mcp.server.auth.provider import (
    AccessToken,
    AuthorizationCode,
    AuthorizationParams,
    OAuthAuthorizationServerProvider,
    RefreshToken,
    construct_redirect_uri,
)
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse, Response

from backend.app.auth import (
    GOOGLE_AUTH_URL,
    GOOGLE_TOKEN_URL,
    GOOGLE_USERINFO_URL,
    create_jwt,
    derive_student_id,
    verify_jwt,
)
from backend.app.config import Settings

log = logging.getLogger("shikshatrace.mcp.oauth")

CLIENTS_CACHE_PATH = Path(__file__).resolve().parent.parent / ".mcp_oauth_clients.json"
DEFAULT_SCOPES = ["tutor"]


class GoogleMCPOAuthProvider(
    OAuthAuthorizationServerProvider[AuthorizationCode, RefreshToken, AccessToken]
):
    """OAuth 2.1 Authorization Server Provider backed by Google OAuth + stateless HS256 JWTs."""

    def __init__(self, settings: Settings, clients_path: Path | None = None):
        self.settings = settings
        self.clients_path = clients_path or CLIENTS_CACHE_PATH
        self._clients: dict[str, OAuthClientInformationFull] = {}
        self._pending_auth: dict[str, dict[str, Any]] = {}
        self._auth_codes: dict[str, AuthorizationCode] = {}
        self._code_claims: dict[str, dict[str, Any]] = {}
        self._revoked_tokens: set[str] = set()
        self._load_clients()

    @property
    def google_callback_url(self) -> str:
        return f"{self.settings.mcp_public_url}/oauth/google/callback"

    def _load_clients(self) -> None:
        if not self.clients_path.exists():
            return
        try:
            raw = json.loads(self.clients_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for cid, info in raw.items():
                    self._clients[cid] = OAuthClientInformationFull.model_validate(info)
        except Exception as exc:
            log.warning("Could not load cached MCP OAuth clients (%s)", exc)

    def _save_clients(self) -> None:
        try:
            serialized = {cid: info.model_dump(mode="json") for cid, info in self._clients.items()}
            self.clients_path.write_text(json.dumps(serialized, indent=2), encoding="utf-8")
        except Exception as exc:
            log.warning("Could not persist MCP OAuth clients (%s)", exc)

    async def get_client(self, client_id: str) -> OAuthClientInformationFull | None:
        return self._clients.get(client_id)

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        if not client_info.client_id:
            client_info.client_id = f"mcp_{secrets.token_urlsafe(16)}"
        self._clients[client_info.client_id] = client_info
        self._save_clients()

    async def authorize(self, client: OAuthClientInformationFull, params: AuthorizationParams) -> str:
        """Start OAuth 2.1 flow by redirecting the student's browser to Google Sign-In."""
        bridge_state = secrets.token_urlsafe(24)
        self._pending_auth[bridge_state] = {
            "client_id": client.client_id,
            "redirect_uri": str(params.redirect_uri),
            "redirect_uri_provided_explicitly": params.redirect_uri_provided_explicitly,
            "code_challenge": params.code_challenge,
            "mcp_state": params.state,
            "scopes": list(params.scopes or DEFAULT_SCOPES),
            "resource": params.resource,
            "expires_at": time.time() + 600,
        }
        google_params = urlencode(
            {
                "client_id": self.settings.google_client_id,
                "redirect_uri": self.google_callback_url,
                "response_type": "code",
                "scope": "openid email profile",
                "state": bridge_state,
                "access_type": "online",
                "prompt": "select_account",
            }
        )
        return f"{GOOGLE_AUTH_URL}?{google_params}"

    async def handle_google_callback(self, request: Request, store: Any = None) -> Response:
        """Handle Google's redirect, upsert student identity, and redirect back to ChatGPT with an auth code."""
        error = request.query_params.get("error")
        bridge_state = request.query_params.get("state", "")
        google_code = request.query_params.get("code", "")

        pending = self._pending_auth.pop(bridge_state, None)
        if not pending or pending["expires_at"] < time.time():
            return JSONResponse({"error": "invalid_request", "detail": "OAuth state expired or invalid."}, status_code=400)

        if error or not google_code:
            err_url = construct_redirect_uri(
                pending["redirect_uri"],
                error=error or "access_denied",
                state=pending.get("mcp_state"),
            )
            return RedirectResponse(url=err_url, status_code=302)

        async with httpx.AsyncClient(timeout=15.0) as client:
            token_resp = await client.post(
                GOOGLE_TOKEN_URL,
                data={
                    "code": google_code,
                    "client_id": self.settings.google_client_id,
                    "client_secret": self.settings.google_client_secret,
                    "redirect_uri": self.google_callback_url,
                    "grant_type": "authorization_code",
                },
            )
            if token_resp.status_code != 200:
                return JSONResponse(
                    {"error": "server_error", "detail": "Failed to exchange Google authorization code."},
                    status_code=502,
                )
            google_access_token = token_resp.json().get("access_token")
            if not google_access_token:
                return JSONResponse({"error": "server_error", "detail": "Missing Google access token."}, status_code=502)

            userinfo_resp = await client.get(
                GOOGLE_USERINFO_URL,
                headers={"Authorization": f"Bearer {google_access_token}"},
            )
            if userinfo_resp.status_code != 200:
                return JSONResponse({"error": "server_error", "detail": "Failed to load Google profile."}, status_code=502)
            userinfo = userinfo_resp.json()

        google_sub = str(userinfo.get("sub", ""))
        student_id = derive_student_id(google_sub)
        email = str(userinfo.get("email", ""))
        name = str(userinfo.get("name", "Student"))
        picture = str(userinfo.get("picture", ""))

        # Persist Google identity to Supabase / StateStore if available
        if store is not None and hasattr(store, "upsert_student_identity"):
            try:
                store.upsert_student_identity(
                    student_id=student_id,
                    email=email,
                    display_name=name,
                    avatar_url=picture,
                    auth_provider="google",
                )
            except Exception as exc:
                log.warning("Could not persist OAuth identity during MCP login (%s)", exc)

        mcp_code = f"st_code_{secrets.token_urlsafe(24)}"
        auth_code = AuthorizationCode(
            code=mcp_code,
            scopes=pending["scopes"],
            expires_at=time.time() + 300,
            client_id=pending["client_id"],
            code_challenge=pending["code_challenge"],
            redirect_uri=pending["redirect_uri"],
            redirect_uri_provided_explicitly=pending["redirect_uri_provided_explicitly"],
            resource=pending.get("resource"),
            subject=student_id,
        )
        self._auth_codes[mcp_code] = auth_code
        self._code_claims[mcp_code] = {
            "sub": google_sub,
            "student_id": student_id,
            "email": email,
            "name": name,
            "picture": picture,
        }

        redirect_back = construct_redirect_uri(
            pending["redirect_uri"],
            code=mcp_code,
            state=pending.get("mcp_state"),
        )
        return RedirectResponse(url=redirect_back, status_code=302)

    async def load_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: str
    ) -> AuthorizationCode | None:
        code_obj = self._auth_codes.get(authorization_code)
        if not code_obj:
            return None
        if code_obj.client_id != client.client_id or code_obj.expires_at < time.time():
            self._auth_codes.pop(authorization_code, None)
            self._code_claims.pop(authorization_code, None)
            return None
        return code_obj

    def _mint_tokens(
        self,
        *,
        client_id: str,
        student_id: str,
        claims: dict[str, Any],
        scopes: list[str],
        resource: str | None,
    ) -> OAuthToken:
        expires_in = self.settings.jwt_expire_seconds
        common = {
            "sub": claims.get("sub", student_id),
            "student_id": student_id,
            "email": claims.get("email", ""),
            "name": claims.get("name", "Student"),
            "picture": claims.get("picture", ""),
            "client_id": client_id,
            "scopes": scopes or DEFAULT_SCOPES,
            "resource": resource,
        }
        access_jwt = create_jwt(
            {**common, "purpose": "session"},
            secret=self.settings.jwt_secret,
            expires_in=expires_in,
        )
        refresh_jwt = create_jwt(
            {**common, "purpose": "mcp_refresh"},
            secret=self.settings.jwt_secret,
            expires_in=30 * 86400,
        )
        return OAuthToken(
            access_token=access_jwt,
            token_type="Bearer",
            expires_in=expires_in,
            scope=" ".join(scopes or DEFAULT_SCOPES),
            refresh_token=refresh_jwt,
        )

    async def exchange_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: AuthorizationCode
    ) -> OAuthToken:
        self._auth_codes.pop(authorization_code.code, None)
        claims = self._code_claims.pop(authorization_code.code, {})
        student_id = authorization_code.subject or claims.get("student_id", "")
        if not student_id:
            raise ValueError("Authorization code is missing verified student_id")
        return self._mint_tokens(
            client_id=client.client_id or authorization_code.client_id,
            student_id=student_id,
            claims=claims,
            scopes=authorization_code.scopes or DEFAULT_SCOPES,
            resource=authorization_code.resource,
        )

    async def load_access_token(self, token: str) -> AccessToken | None:
        if not token or token in self._revoked_tokens:
            return None
        try:
            payload = verify_jwt(token, self.settings.jwt_secret)
        except ValueError:
            return None
        if payload.get("purpose") != "session" or not payload.get("student_id"):
            return None
        return AccessToken(
            token=token,
            client_id=str(payload.get("client_id") or "shikshatrace"),
            scopes=list(payload.get("scopes") or DEFAULT_SCOPES),
            expires_at=int(payload["exp"]) if payload.get("exp") else None,
            resource=payload.get("resource"),
            subject=str(payload["student_id"]),
            claims={
                "student_id": str(payload["student_id"]),
                "email": payload.get("email", ""),
                "name": payload.get("name", ""),
                "picture": payload.get("picture", ""),
            },
        )

    async def load_refresh_token(
        self, client: OAuthClientInformationFull, refresh_token: str
    ) -> RefreshToken | None:
        if not refresh_token or refresh_token in self._revoked_tokens:
            return None
        try:
            payload = verify_jwt(refresh_token, self.settings.jwt_secret)
        except ValueError:
            return None
        if payload.get("purpose") != "mcp_refresh" or not payload.get("student_id"):
            return None
        if client.client_id and payload.get("client_id") != client.client_id:
            return None
        return RefreshToken(
            token=refresh_token,
            client_id=str(payload.get("client_id") or client.client_id or ""),
            scopes=list(payload.get("scopes") or DEFAULT_SCOPES),
            expires_at=int(payload["exp"]) if payload.get("exp") else None,
            subject=str(payload["student_id"]),
        )

    async def exchange_refresh_token(
        self,
        client: OAuthClientInformationFull,
        refresh_token: RefreshToken,
        scopes: list[str],
    ) -> OAuthToken:
        payload = verify_jwt(refresh_token.token, self.settings.jwt_secret)
        self._revoked_tokens.add(refresh_token.token)
        return self._mint_tokens(
            client_id=client.client_id or refresh_token.client_id,
            student_id=str(payload["student_id"]),
            claims=payload,
            scopes=scopes or refresh_token.scopes or DEFAULT_SCOPES,
            resource=payload.get("resource"),
        )

    async def revoke_token(self, token: AccessToken | RefreshToken) -> None:
        self._revoked_tokens.add(token.token)

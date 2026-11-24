"""End-to-end tests for ChatGPT MCP OAuth 2.1 + PKCE + Dynamic Client Registration bridge."""
import base64
import hashlib
from urllib.parse import parse_qs, urlparse

from starlette.testclient import TestClient

from backend.app.config import Settings
from backend.app.mcp_oauth import GoogleMCPOAuthProvider
from backend.mcp_server import build_mcp_server


def _pkce_pair(verifier: str = "test-pkce-verifier-string-1234567890-abcdef") -> tuple[str, str]:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def _make_oauth_settings(tmp_path) -> Settings:
    return Settings(
        USE_REAL_EVALUATOR=False,
        USE_REAL_GLASSKT=False,
        USE_REAL_PATHFORGE=False,
        REDIS_URL="",
        SUPABASE_URL="",
        SUPABASE_KEY="",
        GOOGLE_CLIENT_ID="fake-google-client.apps.googleusercontent.com",
        GOOGLE_CLIENT_SECRET="fake-google-secret",
        JWT_SECRET="mcp-oauth-test-secret-key-999",
        MCP_PUBLIC_URL="https://demo.ngrok-free.dev",
        MCP_OAUTH_ENABLED=True,
    )


def test_mcp_oauth_discovery_and_401_challenge(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "backend.app.mcp_oauth.CLIENTS_CACHE_PATH",
        tmp_path / "clients.json",
    )
    settings = _make_oauth_settings(tmp_path)
    server, _provider = build_mcp_server(settings)
    client = TestClient(server.streamable_http_app())

    # 1. Protected resource metadata (RFC 9728)
    pr = client.get("/.well-known/oauth-protected-resource/mcp")
    if pr.status_code == 404:
        pr = client.get("/.well-known/oauth-protected-resource")
    assert pr.status_code == 200
    assert "https://demo.ngrok-free.dev" in str(pr.json()["authorization_servers"])

    # 2. Authorization server metadata (RFC 8414)
    as_meta = client.get("/.well-known/oauth-authorization-server")
    assert as_meta.status_code == 200
    meta = as_meta.json()
    assert meta["registration_endpoint"].endswith("/register")
    assert meta["authorization_endpoint"].endswith("/authorize")
    assert meta["token_endpoint"].endswith("/token")

    # 3. Unauthenticated POST /mcp must return 401 + WWW-Authenticate
    unauth = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert unauth.status_code == 401
    assert "bearer" in unauth.headers.get("www-authenticate", "").lower()


def test_mcp_oauth_full_dcr_pkce_google_bridge_flow(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "backend.app.mcp_oauth.CLIENTS_CACHE_PATH",
        tmp_path / "clients.json",
    )
    settings = _make_oauth_settings(tmp_path)
    server, provider = build_mcp_server(settings)
    assert isinstance(provider, GoogleMCPOAuthProvider)

    # Mock Google's token + userinfo endpoints during callback
    class _FakeResp:
        def __init__(self, payload):
            self.status_code = 200
            self._payload = payload

        def json(self):
            return self._payload

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, data=None):
            return _FakeResp({"access_token": "google-access-token-xyz"})

        async def get(self, url, headers=None):
            return _FakeResp(
                {
                    "sub": "117428145289000111",
                    "email": "student@school.edu",
                    "name": "Aarav Sharma",
                    "picture": "https://example.com/avatar.png",
                }
            )

    monkeypatch.setattr("backend.app.mcp_oauth.httpx.AsyncClient", _FakeAsyncClient)

    client = TestClient(server.streamable_http_app())

    # 1. Dynamic Client Registration (as ChatGPT does)
    reg = client.post(
        "/register",
        json={
            "client_name": "ChatGPT",
            "redirect_uris": ["https://chatgpt.com/connector_platform_oauth_redirect"],
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
            "token_endpoint_auth_method": "none",
        },
    )
    assert reg.status_code in (200, 201)
    client_id = reg.json()["client_id"]

    # 2. Authorization request redirects to Google consent screen
    verifier, challenge = _pkce_pair()
    auth_resp = client.get(
        "/authorize",
        params={
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": "https://chatgpt.com/connector_platform_oauth_redirect",
            "scope": "tutor",
            "state": "chatgpt-state-77",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
        follow_redirects=False,
    )
    assert auth_resp.status_code == 302
    google_loc = auth_resp.headers["location"]
    assert google_loc.startswith("https://accounts.google.com/o/oauth2/v2/auth?")
    bridge_state = parse_qs(urlparse(google_loc).query)["state"][0]

    # 3. Google redirects back to /oauth/google/callback -> redirects back to ChatGPT with MCP code
    cb_resp = client.get(
        "/oauth/google/callback",
        params={"code": "google-auth-code-123", "state": bridge_state},
        follow_redirects=False,
    )
    assert cb_resp.status_code == 302
    chatgpt_loc = cb_resp.headers["location"]
    assert chatgpt_loc.startswith("https://chatgpt.com/connector_platform_oauth_redirect?")
    qs = parse_qs(urlparse(chatgpt_loc).query)
    assert qs["state"][0] == "chatgpt-state-77"
    mcp_code = qs["code"][0]

    # 4. ChatGPT exchanges MCP code + PKCE verifier for Bearer JWT + Refresh token
    tok_resp = client.post(
        "/token",
        data={
            "grant_type": "authorization_code",
            "code": mcp_code,
            "redirect_uri": "https://chatgpt.com/connector_platform_oauth_redirect",
            "client_id": client_id,
            "code_verifier": verifier,
        },
    )
    assert tok_resp.status_code == 200
    tokens = tok_resp.json()
    assert tokens["token_type"].lower() == "bearer"
    assert tokens["access_token"]
    assert tokens["refresh_token"]

    # 5. Access token verifies cleanly and maps to deterministic Google student_id
    import asyncio

    loaded = asyncio.run(provider.load_access_token(tokens["access_token"]))
    assert loaded is not None
    assert loaded.subject == "g_117428145289000111"
    assert loaded.claims["email"] == "student@school.edu"

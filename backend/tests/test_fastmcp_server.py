"""Tests for FastMCP tool registration, zero-trust identity injection, and app factories."""
import asyncio

from mcp.server.auth.middleware.auth_context import auth_context_var
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from mcp.server.auth.provider import AccessToken
from starlette.applications import Starlette

from backend.mcp_server import (
    create_sse_app,
    create_streamable_http_app,
    get_student_profile,
    mcp,
    reset_student,
    tutor_next_move,
)


def _with_user(student_id: str):
    token = AccessToken(
        token="fake-jwt-for-unit-test",
        client_id="chatgpt-client",
        scopes=["tutor"],
        subject=student_id,
        claims={"student_id": student_id},
    )
    return auth_context_var.set(AuthenticatedUser(token))


def test_fastmcp_tools_registration_has_no_student_id_arg():
    tools = asyncio.run(mcp.list_tools())
    by_name = {t.name: t for t in tools}
    assert {"tutor_next_move", "get_student_profile", "reset_student"} <= set(by_name)
    # Zero-trust guarantee: student_id must NOT be an LLM-supplied argument on any tool
    for name in ("tutor_next_move", "get_student_profile", "reset_student"):
        props = by_name[name].inputSchema.get("properties", {})
        assert "student_id" not in props


def test_fastmcp_tutor_next_move_uses_token_identity(monkeypatch):
    monkeypatch.setenv("USE_REAL_EVALUATOR", "false")
    monkeypatch.setenv("USE_REAL_GLASSKT", "false")
    ctx = _with_user("g_fastmcp_test_user")
    try:
        res = tutor_next_move(
            current_prompt="For the quadratic equation x^2 - 5x + 6 = 0, what are the factors?",
            chat_history_summary="Student asked about quadratic equations",
        )
        assert isinstance(res, dict)
        assert "pedagogical_instruction" in res
        assert "identified_concept_id" in res
        assert "updated_mastery_vector" in res
        assert "prompt_level" in res
        assert "xp_awarded" in res
        assert len(res["updated_mastery_vector"]) == 15

        prof = get_student_profile()
        assert prof["student_id"] == "g_fastmcp_test_user"
        assert len(prof["mastery_vector"]) == 15
    finally:
        auth_context_var.reset(ctx)


def test_fastmcp_profile_and_reset_isolated_per_user():
    ctx_a = _with_user("g_user_alpha")
    try:
        prof = get_student_profile()
        assert prof["student_id"] == "g_user_alpha"
        reset_prof = reset_student()
        assert reset_prof["student_id"] == "g_user_alpha"
        assert reset_prof["total_xp"] == 0
        assert reset_prof["error_streak"] == 0
    finally:
        auth_context_var.reset(ctx_a)


def test_fastmcp_app_factories():
    sse_app = create_sse_app()
    assert isinstance(sse_app, Starlette)

    http_app = create_streamable_http_app()
    assert isinstance(http_app, Starlette)


def test_fastmcp_tutor_next_move_attaches_sticky_session_rule(monkeypatch):
    monkeypatch.setenv("USE_REAL_EVALUATOR", "false")
    monkeypatch.setenv("USE_REAL_GLASSKT", "false")
    ctx = _with_user("g_sticky_user")
    try:
        res = tutor_next_move(
            current_prompt="Solve x^2 - 5x + 6 = 0",
            chat_history_summary="",
        )
        assert "session_rule" in res
        assert "tutor_next_move" in res["session_rule"]
        assert "MANDATORY SESSION RULE" in res["pedagogical_instruction"]
        assert "EVERY subsequent student message" in mcp.instructions
    finally:
        auth_context_var.reset(ctx)

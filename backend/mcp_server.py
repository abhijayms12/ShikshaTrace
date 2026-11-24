"""ShikshaTrace FastMCP Server Bridge.

Exposes the Socratic tutoring pipeline to host LLM applications (ChatGPT plugin / MCP client)
as part of the Dual-Mode Architecture (ChatGPT plugin via MCP server + React analytics dashboard).
Configured for streamable HTTP, SSE, and stdio transports.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Any, Optional

import httpx
from mcp.server.fastmcp import FastMCP

from backend.app.config import get_settings
from backend.app.pipeline import OrchestrationPipeline
from shared.schemas import EvaluateRequest

log = logging.getLogger("shikshatrace.mcp")
BACKEND_URL = os.getenv("SHIKSHA_BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")


def _forward_to_backend(method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Forward MCP tool calls to live FastAPI server so Dashboard & ChatGPT share state."""
    if os.getenv("PYTEST_CURRENT_TEST"):
        return None
    try:
        timeout = httpx.Timeout(30.0, connect=0.2)
        with httpx.Client(timeout=timeout) as client:
            if method == "GET":
                resp = client.get(f"{BACKEND_URL}{path}")
            else:
                resp = client.post(f"{BACKEND_URL}{path}", json=payload)
            if resp.status_code == 200:
                return resp.json()
    except Exception:
        return None
    return None

# Pipeline singleton for the MCP server
_pipeline: Optional[OrchestrationPipeline] = None


def get_pipeline() -> OrchestrationPipeline:
    """Return cached OrchestrationPipeline instance or initialize a new one."""
    global _pipeline
    if _pipeline is None:
        _pipeline = OrchestrationPipeline(get_settings())
    return _pipeline


# FastMCP Server Instance
mcp = FastMCP(
    name="ShikshaTrace Socratic Tutor",
    instructions=(
        "ShikshaTrace is a Socratic CBSE Class 10 Maths reasoning tutor. "
        "ALWAYS call tutor_next_move on every student message or uploaded math photo BEFORE replying. "
        "If the student uploads one or more photos of handwritten work or geometry diagrams, transcribe "
        "EVERY visible equation, step, and label VERBATIM in clean ASCII/LaTeX (preserving all algebraic, "
        "sign, and arithmetic mistakes exactly as written — NEVER correct or simplify them) into "
        "current_prompt prefixed with '[From uploaded photo]: '. "
        "Follow the returned pedagogical_instruction strictly and NEVER reveal the final answer."
    ),
    host="0.0.0.0",
    port=8001,
)


@mcp.tool()
def tutor_next_move(
    student_id: str,
    current_prompt: str,
    chat_history_summary: str = "",
) -> dict[str, Any]:
    """Evaluate a student's prompt or uploaded math photo(s) and get the tutor's next pedagogical move.

    Args:
        student_id: Unique student identifier (e.g. 'stu_101' or the student's Google OAuth ID 'g_...').
        current_prompt: The student's exact raw message. If the student uploaded 1 or more images of
            handwritten math work, include their typed message (if any) followed by
            '[From uploaded photo]: ' and a VERBATIM transcription of every equation/step in order
            (using standard math notation like x^2 - 5x + 6 = 0). DO NOT fix, simplify, or correct
            any student errors — SymPy and GlassKT require the student's exact written steps.
        chat_history_summary: Concise 1-2 sentence summary of the prior 1-2 turns (current equation
            and last tutor hint) for continuity.

    Returns:
        Validated JSON response containing pedagogical_instruction, concept_id,
        prompt_level, csi_score, lis_score, xp_awarded, and updated_mastery_vector.
    """
    payload = {
        "student_id": student_id,
        "current_prompt": current_prompt,
        "chat_history_summary": chat_history_summary or "",
    }
    if synced := _forward_to_backend("POST", "/api/v1/evaluate-prompt", payload):
        return synced

    pipeline = get_pipeline()
    req = EvaluateRequest(**payload)
    result = pipeline.evaluate(req)
    return result.model_dump()


@mcp.tool()
def get_student_profile(student_id: str) -> dict[str, Any]:
    """Retrieve a student's current 15-concept mastery vector, XP, and turn history.

    Args:
        student_id: Unique student identifier.

    Returns:
        Student profile including mastery vector and history.
    """
    if synced := _forward_to_backend("GET", f"/api/v1/student/{student_id}/profile"):
        return synced

    pipeline = get_pipeline()
    profile = pipeline.store.get_student_state(student_id)
    return profile.model_dump()


@mcp.tool()
def reset_student(student_id: str) -> dict[str, Any]:
    """Reset a student's session to cold-start defaults (0.50 mastery, 0 XP).

    Args:
        student_id: Unique student identifier to reset.

    Returns:
        Cold-start student profile.
    """
    if synced := _forward_to_backend("POST", f"/api/v1/student/{student_id}/reset"):
        return synced

    pipeline = get_pipeline()
    profile = pipeline.store.reset_student_state(student_id)
    return profile.model_dump()


# Convenience factory helpers for Starlette / ASGI integration
def create_sse_app():
    """Return the Starlette ASGI application configured for SSE transport."""
    return mcp.sse_app()


def create_streamable_http_app():
    """Return the Starlette ASGI application configured for streamable HTTP transport."""
    return mcp.streamable_http_app()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ShikshaTrace FastMCP Server")
    parser.add_argument(
        "--transport",
        choices=["sse", "streamable-http", "stdio"],
        default="sse",
        help="Transport protocol (sse, streamable-http, or stdio)",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Bind host for network transports")
    parser.add_argument("--port", type=int, default=8001, help="Bind port for network transports")
    args = parser.parse_args()

    mcp.settings.host = args.host
    mcp.settings.port = args.port

    print(f"Starting ShikshaTrace FastMCP Server on {args.host}:{args.port} using {args.transport} transport...")
    mcp.run(transport=args.transport)


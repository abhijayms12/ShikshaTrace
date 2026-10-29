import asyncio
from backend.mcp_server import (
    mcp,
    tutor_next_move,
    get_student_profile,
    reset_student,
    create_sse_app,
    create_streamable_http_app,
)
from starlette.applications import Starlette


def test_fastmcp_tools_registration():
    tools = asyncio.run(mcp.list_tools())
    tool_names = [t.name for t in tools]
    assert "tutor_next_move" in tool_names
    assert "get_student_profile" in tool_names
    assert "reset_student" in tool_names


def test_fastmcp_tutor_next_move():
    res = tutor_next_move(
        student_id="stu_fastmcp_test",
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


def test_fastmcp_profile_and_reset():
    prof = get_student_profile("stu_fastmcp_test")
    assert isinstance(prof, dict)
    assert prof["student_id"] == "stu_fastmcp_test"
    assert len(prof["mastery_vector"]) == 15

    reset_prof = reset_student("stu_fastmcp_test")
    assert reset_prof["student_id"] == "stu_fastmcp_test"
    assert reset_prof["total_xp"] == 0
    assert reset_prof["error_streak"] == 0


def test_fastmcp_app_factories():
    sse_app = create_sse_app()
    assert isinstance(sse_app, Starlette)

    http_app = create_streamable_http_app()
    assert isinstance(http_app, Starlette)

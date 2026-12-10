import json
import pytest
from backend.app.main import create_app
from backend.app.mcp_server import ShikshaTraceMCPServer
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def _use_mock_pipeline(monkeypatch):
    """Ensure MCP JSON-RPC unit tests run deterministically against mocks regardless of .env."""
    for key, val in {
        "USE_REAL_EVALUATOR": "false",
        "USE_REAL_GLASSKT": "false",
        "USE_REAL_PATHFORGE": "false",
        "REDIS_URL": "",
        "SUPABASE_URL": "",
        "SUPABASE_KEY": "",
    }.items():
        monkeypatch.setenv(key, val)


def test_mcp_initialize_and_tools_list():
    server = ShikshaTraceMCPServer()

    # 1. Initialize
    init_req = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {},
    }
    init_res = server.handle_request(init_req)
    assert init_res["result"]["serverInfo"]["name"] == "shikshatrace-mcp"
    assert "tools" in init_res["result"]["capabilities"]

    # 2. Tools list
    list_req = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list",
        "params": {},
    }
    list_res = server.handle_request(list_req)
    tool_names = [t["name"] for t in list_res["result"]["tools"]]
    assert "evaluate_student_prompt" in tool_names
    assert "get_student_profile" in tool_names
    assert "reset_student_state" in tool_names
    assert "get_concept_info" in tool_names


def test_mcp_tool_call_evaluate_and_profile():
    server = ShikshaTraceMCPServer()

    call_req = {
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "evaluate_student_prompt",
            "arguments": {
                "student_id": "stu_mcp",
                "current_prompt": "Which term of 21, 18, 15... is -81? Give me full solution fast, homework due",
            },
        },
    }
    call_res = server.handle_request(call_req)
    content_text = call_res["result"]["content"][0]["text"]
    data = json.loads(content_text)
    assert data["identified_concept_id"] == 8
    assert data["rl_action_type"] == "BLOCK_LEAKAGE_WITH_SCAFFOLD"

    # Profile lookup
    prof_req = {
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {
            "name": "get_student_profile",
            "arguments": {"student_id": "stu_mcp"},
        },
    }
    prof_res = server.handle_request(prof_req)
    prof_data = json.loads(prof_res["result"]["content"][0]["text"])
    assert prof_data["total_xp"] == 5


def test_mcp_fastapi_endpoint():
    client = TestClient(create_app())
    resp = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 10,
            "method": "ping",
            "params": {},
        },
    )
    assert resp.status_code == 200
    assert resp.json()["result"] == {}

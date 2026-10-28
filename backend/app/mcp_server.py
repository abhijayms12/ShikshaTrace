"""ShikshaTrace Model Context Protocol (MCP) Server.

Provides ChatGPT / LLM clients with direct access to the Socratic tutoring pipeline
as part of the Dual-Mode Architecture (ChatGPT plugin via MCP server + React analytics dashboard).

Supports:
1. Standalone stdio JSON-RPC 2.0 runner (`python -m backend.app.mcp_server`)
2. HTTP JSON-RPC handler for FastAPI integration
"""
import json
import logging
import sys
from typing import Any

from backend.app.config import get_settings
from backend.app.pipeline import OrchestrationPipeline
from shared.concepts import get_concept
from shared.schemas import PromptEvaluationRequest

log = logging.getLogger("shikshatrace.mcp")

SERVER_INFO = {
    "name": "shikshatrace-mcp",
    "version": "0.1.0",
}

PROTOCOL_VERSION = "2024-11-05"

TOOLS_DEFINITIONS = [
    {
        "name": "evaluate_student_prompt",
        "description": (
            "Evaluate a student's maths doubt or step for CBSE Class 10. "
            "Updates knowledge mastery across 15 concepts, computes XP and prompt tier, "
            "and generates a plain-English pedagogical instruction for the Socratic reply. "
            "Call this on EVERY student turn before replying."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["student_id", "current_prompt"],
            "properties": {
                "student_id": {
                    "type": "string",
                    "description": "Unique student identifier (e.g., 'stu_101')",
                },
                "current_prompt": {
                    "type": "string",
                    "description": "The student's raw message or attempted mathematical step",
                },
                "chat_history_summary": {
                    "type": "string",
                    "description": "Short summary of the last 1-2 turns for context",
                    "default": "",
                },
            },
        },
    },
    {
        "name": "get_student_profile",
        "description": "Retrieve a student's live 15-concept mastery vector, total XP, current level, affect state, and history log.",
        "inputSchema": {
            "type": "object",
            "required": ["student_id"],
            "properties": {
                "student_id": {
                    "type": "string",
                    "description": "Student identifier code",
                },
            },
        },
    },
    {
        "name": "reset_student_state",
        "description": "Reset a student's learning profile to cold-start defaults (0.50 mastery on all 15 concepts, 0 XP, 0 streak).",
        "inputSchema": {
            "type": "object",
            "required": ["student_id"],
            "properties": {
                "student_id": {
                    "type": "string",
                    "description": "Student identifier code to reset",
                },
            },
        },
    },
    {
        "name": "get_concept_info",
        "description": "Look up CBSE Class 10 concept metadata (name, chapter, prerequisites, common misconceptions, and Socratic guiding question) by ID (0-14).",
        "inputSchema": {
            "type": "object",
            "required": ["concept_id"],
            "properties": {
                "concept_id": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 14,
                    "description": "Concept ID from 0 to 14",
                },
            },
        },
    },
]


class ShikshaTraceMCPServer:
    """Zero-dependency JSON-RPC 2.0 MCP server handler."""

    def __init__(self, pipeline: OrchestrationPipeline | None = None):
        self.pipeline = pipeline or OrchestrationPipeline(get_settings())

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Process incoming JSON-RPC 2.0 request and return response."""
        req_id = request.get("id")
        method = request.get("method")
        params = request.get("params", {})

        # Handle notifications (no response needed)
        if method == "notifications/initialized":
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {},
                    },
                    "serverInfo": SERVER_INFO,
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": TOOLS_DEFINITIONS,
                },
            }

        if method == "tools/call":
            tool_name = params.get("name")
            args = params.get("arguments", {})
            try:
                result_data = self._execute_tool(tool_name, args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(result_data, indent=2),
                            }
                        ],
                    },
                }
            except Exception as exc:
                log.exception("Tool execution error in %s: %s", tool_name, exc)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32000,
                        "message": f"Tool execution failed: {str(exc)}",
                    },
                }

        # Unknown method
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {
                "code": -32601,
                "message": f"Method not found: {method}",
            },
        }

    def _execute_tool(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "evaluate_student_prompt":
            eval_req = PromptEvaluationRequest(
                student_id=args["student_id"],
                current_prompt=args["current_prompt"],
                chat_history_summary=args.get("chat_history_summary", ""),
            )
            response = self.pipeline.evaluate(eval_req)
            return response.model_dump()

        if tool_name == "get_student_profile":
            student_id = args["student_id"]
            profile = self.pipeline.store.get_student_state(student_id)
            return profile.model_dump()

        if tool_name == "reset_student_state":
            student_id = args["student_id"]
            profile = self.pipeline.store.reset_student_state(student_id)
            return profile.model_dump()

        if tool_name == "get_concept_info":
            cid = int(args["concept_id"])
            return get_concept(cid)

        raise ValueError(f"Unknown tool name: {tool_name}")

    def run_stdio(self):
        """Run standard I/O JSON-RPC loop for MCP clients."""
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                resp = self.handle_request(req)
                if resp is not None:
                    sys.stdout.write(json.dumps(resp) + "\n")
                    sys.stdout.flush()
            except Exception as exc:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {str(exc)}"},
                }
                sys.stdout.write(json.dumps(err_resp) + "\n")
                sys.stdout.flush()


def main():
    server = ShikshaTraceMCPServer()
    server.run_stdio()


if __name__ == "__main__":
    main()

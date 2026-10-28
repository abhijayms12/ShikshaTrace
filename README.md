# ShikshaTrace

A Socratic CBSE Class 10 maths tutor with a **Dual-Mode Architecture**:
1. **Mode 1 (Primary / Teaching):** ChatGPT plugin powered by a Model Context Protocol (MCP) server. ChatGPT or any AI agent calls `evaluate_student_prompt` on every turn, receiving real-time diagnostic mastery updates, XP rewards, and pedagogical instructions (empathy, guiding hint, never the final answer).
2. **Mode 2 (Demonstration & Visuals):** A companion React analytics dashboard (Vite + Recharts) for live demonstration, teacher oversight, and mastery telemetry.

Full spec: [docs/handbook.md](docs/handbook.md). API contract: [docs/api_contract.md](docs/api_contract.md).

> The whole pipeline runs end-to-end on **mocks** today. Each member replaces their mock with the real module (see `docs/members/`).

## Architecture (Dual-Mode)

```mermaid
flowchart TD
    subgraph Mode1["Mode 1: ChatGPT Plugin via MCP Server"]
        A["ChatGPT (or LLM Agent)<br/>Invokes evaluate_student_prompt"] -->|"stdio or POST /mcp"| MCP["MCP Server<br/>(backend/app/mcp_server.py)"]
    end
    subgraph B["FastAPI Backend Orchestration (Member 4)"]
        direction LR
        B1["A. Prompt Evaluator (M3)"] --> B2["B. GlassKT Engine (M1)"] --> B3["C. PathForge + Slot Engine (M2, M4)"]
    end
    S[("State Store<br/>In-Memory or Redis")]
    MCP --> B
    B <--> S
    B -->|"pedagogical_instruction"| C["ChatGPT Socratic Reply"]
    subgraph Mode2["Mode 2: React Analytics Dashboard (Demo)"]
        D["React Dashboard (M5)<br/>Live 15-concept HUD, prerequisite graph, XP table"]
    end
    S -->|"GET /api/v1/student/{id}/profile"| D
```

## Setup

Python 3.11+ and Node 18+.

```bash
pip install -r requirements.txt
cd dashboard && npm install
```

## Run (Dual-Mode, all mocks, no keys needed)

From the repo root:

```bash
# Backend REST & MCP JSON-RPC Server (http://localhost:8000, docs at /docs)
uvicorn backend.app.main:app --reload --port 8000

# Standalone MCP Server for ChatGPT / Claude / Cursor via stdio:
python -m backend.app.mcp_server

# React Dashboard (http://localhost:5173), in a second terminal
cd dashboard
npm run dev

# Tests (including contract & MCP test suite)
pytest
```

Try the REST API:

```bash
curl -X POST http://localhost:8000/api/v1/evaluate-prompt \
  -H "Content-Type: application/json" \
  -d '{"student_id":"stu_101","current_prompt":"Which term of 21, 18, 15... is -81? Give me full solution fast, homework due","chat_history_summary":""}'
```

Try the MCP Server over JSON-RPC:

```bash
curl -X POST http://localhost:8000/mcp \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"evaluate_student_prompt","arguments":{"student_id":"stu_101","current_prompt":"I wrote x = (k(-3) + 1(6)) / (k+1) = -1 and k comes out negative"}}}'
```

Then open the dashboard with Student ID `stu_101`.

## Configuration

Copy `.env.example` and export the variables in your shell. Everything defaults to mocks and in-memory state.

| Variable | Effect |
|---|---|
| `USE_REAL_EVALUATOR`, `USE_REAL_GLASSKT`, `USE_REAL_PATHFORGE` | Use a real module instead of its mock (default `false`) |
| `REDIS_URL` | Store state in Redis instead of memory |
| `DEMO_MODE` | Use pre-recorded results for scripted demo prompts and fall back to mocks if a real module or Redis fails |

## Layout

| Folder | Owner |
|---|---|
| `ml/glasskt/` | Member 1 |
| `ml/pathforge/` | Member 2 |
| `evaluator/`, `benchmark/`, `data/q_matrix.json` | Member 3 |
| `backend/` | Member 4 |
| `dashboard/`, `custom_gpt/` | Member 5 |
| `shared/` | Whole team (changes need all-member review) |

Read [AGENTS.md](AGENTS.md) before contributing.

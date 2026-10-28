# Member 5: ChatGPT MCP Client & Analytics Dashboard

**Folders:** `dashboard/` (React + Vite), `custom_gpt/` (MCP client configs & legacy actions). Spec: handbook section "Member 5".

## Architecture Context (Dual-Mode)
Due to OpenAI retiring legacy Custom GPT Actions, ShikshaTrace operates in a **Dual-Mode Architecture**:
1. **Mode 1 (Primary / Teaching):** ChatGPT plugin powered by the Model Context Protocol (MCP) server (`backend/app/mcp_server.py` or `/mcp` JSON-RPC). ChatGPT calls `evaluate_student_prompt` on every turn.
2. **Mode 2 (Demonstration & Visuals):** React analytics dashboard (Vite + Recharts) on port 5173 for live teacher supervision and demo presentations.

## Deliverables
- ChatGPT MCP client integration connected to ShikshaTrace MCP Server (`backend/app/mcp_server.py`)
- React dashboard refreshing every 3 seconds: KPI cards, 15-concept mastery HUD, prerequisite graph, prompt XP history.
- Public privacy page (`custom_gpt/PRIVACY.md` on GitHub Pages).
- Pilot results from 5-10 real Class 10 students.

## Interface
- The dashboard reads `GET /api/v1/student/{id}/profile` (`StudentProfile`).
- ChatGPT invokes MCP tool `evaluate_student_prompt` (or REST `POST /api/v1/evaluate-prompt`).

## Mock to replace
The dashboard already works against the mock backend and has an offline fallback (`dashboard/src/mockProfile.js`). Test and verify live MCP server communication via `python -m backend.app.mcp_server`.

## Dependencies
- Needs Member 4's MCP server (`backend/app/mcp_server.py`) and FastAPI endpoints.
- Needed by Member 3: exact system prompt by Day 2; helps label the 100-prompt test set.

## Checklist
- [ ] **Days 1-2:** configure the MCP client with the five rules; send final system prompt to Member 3 (Day 2); dashboard against mock data.
- [ ] **Day 3:** connect dashboard to live backend; test MCP tool calls locally.
- [ ] **Days 3-6:** stress-test with 20 varied messages (Hinglish, pushback); tighten instructions until tools are called every turn and answers never leak.
- [ ] **Days 7-10:** multi-turn chats beside the live React dashboard; publish privacy page; label prompts independently of Member 3.
- [ ] **Days 11-14:** run the 5-10 student pilot; record levels, CSI, LIS and usability notes; record the 3-minute split-screen backup demo.

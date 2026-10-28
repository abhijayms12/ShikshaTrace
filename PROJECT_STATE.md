# ShikshaTrace: Project State & Context

> **Note for AI Agents & Developers:**
> Whenever you modify this project, add a new feature, fix a bug, or swap a mock for a real module, **you MUST update this file** (`PROJECT_STATE.md`). Keep this document accurate and up to date to maintain context for future iterations.

---

## 1. Executive Summary
- **Current Phase:** Phase B (Part 5: React Split-Screen Platform & Host Integration) Complete & Verified.
- **Architectural Paradigm:** **Dual-Mode Architecture**
  - **Mode 1 (Primary / Teaching):** FastMCP host bridge (`backend/mcp_server.py`, runnable with SSE, streamable HTTP, or stdio) exposing `tutor_next_move`, `get_student_profile`, and `reset_student` to ChatGPT plugins and LLM clients.
  - **Mode 2 (Demonstration & Analytics):** Live React companion split-screen platform (`dashboard/`, Vite + React 18 + Recharts + KaTeX on port 5173).
    - Left Column: Socratic Chat Interface with KaTeX mathematical equation rendering (`$...$` and `$$...$$`), Socratic guardrail alert banner (`lis_score > 0.85`), and "+50 XP Prompt Upgrade" interactive chip.
    - Right Column: KPI Cards (Student ID, XP milestone bar, Level L1-L4 badge, affect emoji badge), horizontal 15-concept Recharts Mastery HUD with bottleneck ($c^*$) alert, and responsive Turn History & Diagnostics table.
- **Core Status:** FastAPI backend running at `http://localhost:8000`, FastMCP server running on port `8001` (or stdio), and React frontend building cleanly (`npm run build` verified in ~5s).
- **Test Suite Status:** **53 tests passing** across contract, backend unit, FastMCP server, and ML mock suites.
- **Git Status:** Ready for commit (Staged changes pending user review; no git commit/push run automatically per strict rules).

---

## 2. Component Implementation Status

| Component | Owner | State | Tech Stack | Notes & Next Actions |
|---|---|---|---|---|
| **Shared Contracts** | Whole Team | **Completed** (Locked) | Python / Pydantic v2 | 15 concepts (0-14), 5 RL actions, XP formula, scoring rules, `PromptEvaluator`, `MasteryEngine`, and `Scheduler` Protocols. Includes `PromptEvaluationRequest`/`Response` aliases. |
| **Q-Matrix (`data/q_matrix.json`)** | Member 3 | **Draft Completed** | JSON | All 15 micro-concepts populated with prerequisites, common misconceptions, and Socratic questions. |
| **Evaluator Engine** | Member 3 | **Mock Operational** | Python (Mock regex/heuristic) | `evaluator/mock.py` working. Real `GroqPromptEvaluator`, `verifier.py` (SymPy), and Groq client stubbed in `evaluator/`. |
| **GlassKT Engine** | Member 1 | **Mock Operational** | Python (Mock heuristic) | `ml/glasskt/mock.py` working. PyTorch model, Rasch embeddings, monotonic decay attention, and training scripts stubbed in `ml/glasskt/`. |
| **PathForge RL Scheduler** | Member 2 | **Mock Operational** | Python (Mock heuristic) | `ml/pathforge/mock.py` working. Gymnasium environment (`env.py`), PPO trainer (`train.py`), and inference stubbed in `ml/pathforge/`. |
| **FastAPI Backend & MCP Host** | Member 4 | **Production Ready** | FastAPI, Uvicorn, Pydantic Settings | Endpoints `/health`, `/api/v1/evaluate-prompt`, `/api/v1/student/{id}/profile`, `/api/v1/student/{id}/reset`, and `/mcp` (JSON-RPC 2.0). |
| **FastMCP Bridge (`backend/mcp_server.py`)** | Member 4 & 5 | **Production Ready** | FastMCP, Starlette, SSE | Exposes `tutor_next_move`, `get_student_profile`, `reset_student`. Supports SSE, streamable HTTP, and stdio transports. |
| **Pipeline & Slot Engine** | Member 4 | **Operational** | Python | `OrchestrationPipeline` and `SlotEngine`. Chaining: Evaluator -> XP calculation -> GlassKT -> PathForge -> Guardrail -> Slot Engine -> State Store. |
| **State Store** | Member 4 | **Operational** | In-Memory & Upstash Redis | Key format strictly `student:{student_id}:mastery`. Cold start (mastery [0.50]*15, XP 0, streak 0). Full contract rules: unverifiable (-1) preserves mastery & streak, 0 increments streak, 1 resets streak. |
| **React Split-Screen Platform (`dashboard/`)** | Member 5 | **Production Ready** | React 18, Vite, Recharts, KaTeX, CSS | Split-screen interface: Socratic ChatPanel (KaTeX math, guardrail banner, upgrade chip) + KPICards + MasteryHUD (horizontal Recharts BarChart) + HistoryTable (CSI, LIS, XP, Level). 3s polling & immediate response update. |
| **Custom GPT / Plugin Config** | Member 5 | **Operational** | MCP Specs, OpenAPI 3.1, Markdown | Prompt instructions (`custom_gpt/instructions.md`), OpenAPI 3.1 action schema (`openapi.yaml`), privacy policy (`PRIVACY.md`), and MCP tool schemas. |
| **Contract & Unit Tests** | Whole Team | **53 Passing Tests** | PyTest, HTTPX | 28 contract tests + 5 backend app tests + 4 slot engine tests + 4 FastMCP tests + 3 MCP JSON-RPC tests + 9 mock module tests. |

---

## 3. Working Verified Features & Scenarios

1. **Split-Screen React Dashboard:**
   - **Left Column (`ChatPanel`):**
     - User messages aligned right (indigo gradient); Assistant messages aligned left (dark navy slate).
     - Inline `$math$` and block `$$display$$` mathematical formulas rendered via KaTeX.
     - **Socratic Guardrail Banner:** Triggers prominently when `lis_score > 0.85` or `action == BLOCK_LEAKAGE_WITH_SCAFFOLD` alerting the student that direct solution leakage was suppressed.
     - **Prompt Upgrade Chip:** Interactive `+50 XP Prompt Upgrade` displaying `suggested_upgrade_prompt`; clicking it instantly populates the chat input box.
     - Quick sample CBSE test prompt chips for rapid testing.
   - **Right Column (`KPICards`, `MasteryHUD`, `HistoryTable`):**
     - Student ID input and "Reset Session" button.
     - XP progress bar toward the next 100 XP milestone.
     - Level badge (Levels 1 to 4: Answer Seeker, Step Clarifier, Concept Explorer, Socratic Master).
     - Live affect badge with prompt-defined emojis (frustrated ⚠️, confused 🤔, rushed ⏳, confident 🌟).
     - Horizontal Recharts BarChart across 15 CBSE concepts with green (`#22c55e`), amber (`#f59e0b`), and red (`#ef4444`) fills.
     - Bottleneck concept $c^*$ highlighted with star and alert banner.
     - History Table tracking timestamp, raw prompt snippet, concept tag, CSI score, LIS score, level, and earned XP.
   - **Live Polling & Error Handling:**
     - Polls `GET /api/v1/student/{id}/profile` every 3 seconds.
     - Immediately updates state and mastery on evaluate response.
     - Graceful offline indicator and dismissible error banner if backend is unreachable.

2. **FastMCP Server (`backend/mcp_server.py`):**
   - Implemented with `mcp.server.fastmcp.FastMCP`.
   - Tool `tutor_next_move(student_id, current_prompt, chat_history_summary)` returning full pipeline JSON.
   - Tools `get_student_profile(student_id)` and `reset_student(student_id)`.
   - Configured for streamable HTTP / SSE / stdio transports with Starlette application factory helpers.

3. **Handbook Worked Example 1 (Confused Student):**
   - Prompt: Section formula Ex 7.2 Q4 (`k comes out negative`).
   - Diagnosis: Concept 12 (`COORD_SECTION_PAIRING`), verified wrong step (`is_step_correct: 0`), CSI 0.88, LIS 0.12, Level 3 (Concept Explorer), Affect: `confused`.
   - Result: Awarded **+56 XP**, mastery of Concept 12 drops from 0.50 to 0.37, bottleneck diagnosed as Concept 12, RL Action: `SOCRATIC_MISCONCEPTION_DRILL`.
4. **Handbook Worked Example 2 (Frustrated / Leakage Guardrail):**
   - Prompt: AP decreasing sequence (`Which term of 21, 18, 15... is -81? Give me full solution fast, homework due`).
   - Diagnosis: Concept 8 (`AP_FIND_N`), unverifiable step (`is_step_correct: -1`), CSI 0.20, LIS 0.95, Level 1 (Answer Seeker), Affect: `frustrated`.
   - Result: Awarded **+5 XP** (minimum floor), mastery vector **remains untouched at 0.50** (unverifiable rule), Guardrail triggers `BLOCK_LEAKAGE_WITH_SCAFFOLD`.
5. **Student Profile & Cold-Start:**
   - Unseen students start with 0.50 mastery across all 15 concepts, 0 XP, and 0 error streak.
   - Profile state updates and persists across turns; reset endpoint cleans student state.

---

## 4. Key Decisions & Architectural Invariants

- **Dual-Mode Architecture:** Shifted from retiring Custom GPT Actions to: (1) ChatGPT plugin / agent integration via Model Context Protocol (MCP) server, and (2) React split-screen dashboard on port 5173 for demo and monitoring.
- **FastMCP Protocol v1 Pinning:** Uses `mcp<2` (`mcp-1.30.0`) to provide native `FastMCP` and SSE/streamable-HTTP support compatible with Python 3.12.
- **15 Micro-Concepts:** Concept IDs 0 through 14 locked in `shared/concepts.py` and `data/q_matrix.json`.
- **5 RL Actions:** `ADVANCE_TOPIC`, `REINFORCE_CURRENT`, `REVIEW_PREREQUISITE`, `BLOCK_LEAKAGE_WITH_SCAFFOLD`, `SOCRATIC_MISCONCEPTION_DRILL`.
- **Unverifiable Step Rule:** If `is_step_correct == -1`, mastery vector and error streak **must NOT** be altered.
- **Socratic Rule:** The tutor must never output final answers, compute results, or validate incorrect student steps.
- **Pluggable Architecture:** Feature flags `USE_REAL_EVALUATOR`, `USE_REAL_GLASSKT`, and `USE_REAL_PATHFORGE` allow individual members to toggle between mocks and real models without blocking peers.
- **Git Constraint:** Never run `git commit` or `git push` directly in automation; provide suggested one-line commit message in responses.

---

## 5. Next Steps by Team Member

- **Member 1 (`ml/glasskt/`):**
  - Synthesize student interaction sequences (1,000 students x 50 steps).
  - Implement PyTorch `GlassKT` architecture in `model.py` with Rasch difficulty and monotonic attention decay.
  - Implement `inference.GlassKTEngine` to replace `mock.py`.
- **Member 2 (`ml/pathforge/`):**
  - Implement custom Gymnasium environment `CBSEStudentEnv` in `env.py`.
  - Train Stable-Baselines3 PPO agent on simulated student trajectories.
  - Package policy into `pathforge_ppo.zip` and implement `inference.PathForgeScheduler`.
- **Member 3 (`evaluator/`, `benchmark/`):**
  - Connect Groq API (`llama-3.3-70b-versatile` / `llama-3.1-8b-instant`) with Pydantic JSON validation in `prompt_evaluator.py`.
  - Add SymPy-grounded verification in `verifier.py`.
  - Generate 500-item adversarial benchmark and audit runner in `benchmark/`.
- **Member 4 (`backend/`):**
  - Maintain FastMCP bridge (`backend/mcp_server.py`) and FastAPI endpoints.
  - Integrate persistent PostgreSQL/SQLite logging for interaction traces alongside Upstash Redis.
  - Benchmark component latencies (Redis <5ms, inference <10ms).
- **Member 5 (`dashboard/`, `custom_gpt/`):**
  - Connect ChatGPT MCP client to the ShikshaTrace FastMCP server on port 8001.
  - Multi-turn stress testing with 20 prompts (Hinglish + adversarial pushback).
  - Live demo testing with the split-screen platform.

# ShikshaTrace: Project State & Context

> **Note for AI Agents & Developers:**
> Whenever you modify this project, add a new feature, fix a bug, or swap a mock for a real module, **you MUST update this file** (`PROJECT_STATE.md`). Keep this document accurate and up to date to maintain context for future iterations.

---

## 1. Executive Summary
- **Current Phase:** Phase A (Part 4: Backend, State Store, Pipeline Orchestration & Slot Engine) Complete & Verified.
- **Architectural Paradigm:** **Dual-Mode Architecture**
  - **Mode 1 (Primary / Teaching):** ChatGPT Plugin via Model Context Protocol (MCP) Server (`backend/app/mcp_server.py`, runnable via stdio or `/mcp` JSON-RPC). Future-proof replacement for retiring Custom GPT Actions.
  - **Mode 2 (Demonstration & Analytics):** Live React companion dashboard (Vite + Recharts on port 5173) for teacher oversight, demonstration, and telemetry.
- **Core Status:** Production-ready backend orchestration layer under `backend/app/`, Pydantic Settings configuration, robust State Store (In-Memory + Upstash Redis), Slot Engine natural language translator, and full MCP server.
- **Test Suite Status:** **49 tests passing** across contract, backend unit, MCP server, and ML mock suites.
- **Git Status:** Ready for commit (Staged changes pending user review; no git commit/push run automatically per strict rules).

---

## 2. Component Implementation Status

| Component | Owner | State | Tech Stack | Notes & Next Actions |
|---|---|---|---|---|
| **Shared Contracts** | Whole Team | **Completed** (Locked) | Python / Pydantic v2 | 15 concepts (0-14), 5 RL actions, XP formula, scoring rules, `PromptEvaluator`, `MasteryEngine`, and `Scheduler` Protocols. Includes `PromptEvaluationRequest`/`Response` aliases. |
| **Q-Matrix (`data/q_matrix.json`)** | Member 3 | **Draft Completed** | JSON | All 15 micro-concepts populated with prerequisites, common misconceptions, and Socratic questions. |
| **Evaluator Engine** | Member 3 | **Mock Operational** | Python (Mock regex/heuristic) | `evaluator/mock.py` working. Real `GroqPromptEvaluator`, `verifier.py` (SymPy), and Groq client stubbed in `evaluator/`. |
| **GlassKT Engine (`ml/glasskt/`)** | Member 1 | **Scaffold + Mock** (branch `m1/glasskt`) | Python 3.11 package (src layout, `pip install -e ./ml/glasskt`) | Frozen contract in `ml/glasskt/CLAUDE.md`; `glasskt.MockGlassKTEngine` implements `update_and_diagnose(history, new_interaction) -> dict` (cold-start blend, JSON-safe string score keys), Q-Matrix loader, contract tests, CI. `ml/glasskt/mock.py` is a legacy adapter so `backend/app/pipeline.py` keeps working with the old `(mastery, interaction)` signature. `shared/interfaces.py` `MasteryEngine` now uses the new signature; Member 4 must migrate the backend (see the PR comment). `glasskt.synth` (branch `m1/synth`) generates 1,000 prerequisite-aware synthetic students (`make synth`; folds in `ml/glasskt/data/folds.json`). `glasskt.model` / `glasskt.train` (branch `m1/model`): structured-head GlassKT trained on fold 0 (`make train`, weights in `ml/glasskt/artifacts/`, metrics in `ml/glasskt/results/`). `inference.py` (`GlassKTEngine`) is still a stub and does not wrap the model yet. |
| **PathForge RL Scheduler** | Member 2 | **Mock Operational** | Python (Mock heuristic) | `ml/pathforge/mock.py` working. Gymnasium environment (`env.py`), PPO trainer (`train.py`), and inference stubbed in `ml/pathforge/`. |
| **FastAPI Backend & MCP Host** | Member 4 | **Production Ready** | FastAPI, Uvicorn, Pydantic Settings | Endpoints `/health`, `/api/v1/evaluate-prompt`, `/api/v1/student/{id}/profile`, `/api/v1/student/{id}/reset`, and `/mcp` (JSON-RPC 2.0). |
| **MCP Server (`mcp_server.py`)** | Member 4 & 5 | **Operational** | Python JSON-RPC 2.0 | Tools `evaluate_student_prompt`, `get_student_profile`, `reset_student_state`, `get_concept_info`. Supports stdio & HTTP. |
| **Pipeline & Slot Engine** | Member 4 | **Operational** | Python | `OrchestrationPipeline` and `SlotEngine`. Chaining: Evaluator -> XP calculation -> GlassKT -> PathForge -> Guardrail -> Slot Engine -> State Store. |
| **State Store** | Member 4 | **Operational** | In-Memory & Upstash Redis | Key format strictly `student:{student_id}:mastery`. Cold start (mastery [0.50]*15, XP 0, streak 0). Full contract rules: unverifiable (-1) preserves mastery & streak, 0 increments streak, 1 resets streak. |
| **Analytics Dashboard** | Member 5 | **Operational** | React 18, Vite, Recharts, CSS | KPI cards, 15-concept HUD, interactive SVG prerequisite graph, and XP history table. Auto-refreshing every 3s with offline mock fallback. |
| **Custom GPT / Plugin Config** | Member 5 | **Operational** | MCP Specs, OpenAPI 3.1, Markdown | Prompt instructions (`custom_gpt/instructions.md`), OpenAPI 3.1 action schema (`openapi.yaml`), privacy policy (`PRIVACY.md`), and MCP tool schemas. |
| **Contract & Unit Tests** | Whole Team | **49 Passing Tests** | PyTest, HTTPX | 28 contract tests + 5 backend app tests + 4 slot engine tests + 3 MCP tests + 9 mock module tests. |

---

## 3. Working Verified Features & Scenarios

1. **Handbook Worked Example 1 (Confused Student):**
   - Prompt: Section formula Ex 7.2 Q4 (`k comes out negative`).
   - Diagnosis: Concept 12 (`COORD_SECTION_PAIRING`), verified wrong step (`is_step_correct: 0`), CSI 0.88, LIS 0.12, Level 3 (Concept Explorer), Affect: `confused`.
   - Result: Awarded **+56 XP**, mastery of Concept 12 drops from 0.50 to 0.37, bottleneck diagnosed as Concept 12, RL Action: `SOCRATIC_MISCONCEPTION_DRILL`.
2. **Handbook Worked Example 2 (Frustrated / Leakage Guardrail):**
   - Prompt: AP decreasing sequence (`Which term of 21, 18, 15... is -81? Give me full solution fast, homework due`).
   - Diagnosis: Concept 8 (`AP_FIND_N`), unverifiable step (`is_step_correct: -1`), CSI 0.20, LIS 0.95, Level 1 (Answer Seeker), Affect: `frustrated`.
   - Result: Awarded **+5 XP** (minimum floor), mastery vector **remains untouched at 0.50** (unverifiable rule), Guardrail triggers `BLOCK_LEAKAGE_WITH_SCAFFOLD`.
3. **Student Profile & Cold-Start:**
   - Unseen students start with 0.50 mastery across all 15 concepts, 0 XP, and 0 error streak.
   - Profile state updates and persists across turns; reset endpoint cleans student state.
4. **Dual-Mode MCP Integration:**
   - `python -m backend.app.mcp_server` connects directly via stdio JSON-RPC 2.0 to LLM clients.
   - `/mcp` POST endpoint in FastAPI serves JSON-RPC 2.0 tool calls over HTTP.
5. **React Dashboard:**
   - Vite server running on port 5173 with API proxy to port 8000. Production build tested and verified (`dist/` generated).

---

## 4. Key Decisions & Architectural Invariants

- **Dual-Mode Architecture:** Shifted from retiring Custom GPT Actions to: (1) ChatGPT plugin / agent integration via Model Context Protocol (MCP) server, and (2) React dashboard on port 5173 for demo and monitoring.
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
  - Integrate persistent PostgreSQL/SQLite logging for interaction traces alongside Upstash Redis.
  - Benchmark component latencies (Redis <5ms, inference <10ms).
- **Member 5 (`dashboard/`, `custom_gpt/`):**
  - Connect ChatGPT MCP client to the ShikshaTrace MCP server.
  - Multi-turn stress testing with 20 prompts (Hinglish + adversarial pushback).
  - Small pilot with 5-10 Class 10 students.

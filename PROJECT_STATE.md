# ShikshaTrace: Project State & Context

> **Note for AI Agents & Developers:**
> Whenever you modify this project, add a new feature, fix a bug, or swap a mock for a real module, **you MUST update this file** (`PROJECT_STATE.md`). Keep this document accurate and up to date to maintain context for future iterations.

---

## 1. Executive Summary
- **Current Phase:** Phase 1 — Scaffold Complete & Operational (Day 1-2 Milestone Achieved).
- **Core Status:** Complete monorepo scaffold in place with deterministic mocks, end-to-end working pipeline, FastAPI backend, React (Vite) live dashboard, and 43 passing contract/unit tests.
- **Git HEAD:** `main` branch initialized and pushed.
- **Next Primary Objective:** Begin parallel development of real modules across Member 1 (`ml/glasskt/`), Member 2 (`ml/pathforge/`), Member 3 (`evaluator/`), Member 4 (`backend/` persistence & logging), and Member 5 (`custom_gpt/` & `dashboard/`).

---

## 2. Component Implementation Status

| Component | Owner | State | Tech Stack | Notes & Next Actions |
|---|---|---|---|---|
| **Shared Contracts** | Whole Team | **Completed** (Locked) | Python / Pydantic v2 | 15 concepts (0-14), 5 RL actions, XP formula, scoring rules, `PromptEvaluator`, `MasteryEngine`, and `Scheduler` Protocols. |
| **Q-Matrix (`data/q_matrix.json`)** | Member 3 | **Draft Completed** | JSON | All 15 micro-concepts populated with prerequisites, common misconceptions, and Socratic questions. Member 3 to verify edges & add gold solutions. |
| **Evaluator Engine** | Member 3 | **Mock Operational** | Python (Mock regex/heuristic) | `evaluator/mock.py` working. Real `GroqPromptEvaluator`, `verifier.py` (SymPy), and Groq client stubbed in `evaluator/`. |
| **GlassKT Engine** | Member 1 | **Mock Operational** | Python (Mock heuristic) | `ml/glasskt/mock.py` working. PyTorch model, Rasch embeddings, monotonic decay attention, and training scripts stubbed in `ml/glasskt/`. |
| **PathForge RL Scheduler** | Member 2 | **Mock Operational** | Python (Mock heuristic) | `ml/pathforge/mock.py` working. Gymnasium environment (`env.py`), PPO trainer (`train.py`), and inference stubbed in `ml/pathforge/`. |
| **FastAPI Backend** | Member 4 | **Operational** | FastAPI, Uvicorn, Pydantic v2 | Endpoints `/health`, `/api/v1/evaluate-prompt`, `/api/v1/student/{id}/profile`, `/api/v1/student/{id}/reset` fully functioning. |
| **Pipeline & Slot Engine** | Member 4 | **Operational** | Python | End-to-end pipeline handles evaluator -> GlassKT -> PathForge -> slot engine. Dynamic fallback to mocks via `DEMO_MODE=true` and flags `USE_REAL_*`. |
| **State Store** | Member 4 | **Operational** | In-Memory (default) / Redis | `InMemoryStateStore` and `RedisStateStore` (`student:{id}:mastery` key) ready. PostgreSQL/SQLite logging to be added. |
| **Analytics Dashboard** | Member 5 | **Operational** | React 18, Vite, Recharts, CSS | KPI cards, 15-concept HUD, interactive SVG prerequisite graph, and XP history table. Auto-refreshing every 3s with offline mock fallback. |
| **Custom GPT Specs** | Member 5 | **Operational** | OpenAPI 3.1, Markdown | Prompt instructions (`custom_gpt/instructions.md`), OpenAPI 3.1 action schema (`openapi.yaml`), and privacy policy (`PRIVACY.md`) ready. |
| **Contract & Unit Tests** | Whole Team | **43 Passing Tests** | PyTest, HTTPX | Tests contract compliance, cold start, handbook examples 1 & 2, XP formulas, level boundaries, and unverifiable step rules. |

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
4. **React Dashboard:**
   - Vite server running on port 5173 with API proxy to port 8000. Production build tested and verified (`dist/` generated).

---

## 4. Key Decisions & Architectural Invariants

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
  - Expose FastAPI server over static ngrok domain for ChatGPT Action testing.
  - Integrate persistent PostgreSQL/SQLite logging for interaction traces alongside Upstash Redis.
  - Benchmark component latencies (Redis <5ms, inference <10ms).
- **Member 5 (`dashboard/`, `custom_gpt/`):**
  - Configure Custom GPT on OpenAI platform using `custom_gpt/instructions.md` and `custom_gpt/openapi.yaml`.
  - Host `custom_gpt/PRIVACY.md` publicly (e.g. GitHub Pages).
  - Multi-turn stress testing with 20 prompts (Hinglish + adversarial pushback).

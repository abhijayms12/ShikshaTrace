# ShikshaTrace: Project State & Context

> **Note for AI Agents & Developers:**
> Whenever you modify this project, add a new feature, fix a bug, or swap a mock for a real module, **you MUST update this file** (`PROJECT_STATE.md`). Keep this document accurate and up to date to maintain context for future iterations.

---

## 1. Executive Summary
- **Current Phase:** Full end-to-end system (GlassKT, PathForge PPO, Groq+SymPy Evaluator, FastAPI/FastMCP OAuth 2.1, Normalized Supabase DB, React Dashboard), updated public-ready `README.md`, and complete paper in both IEEE conference (`paper/main.tex`, `paper/main.pdf`) and IEEE Access (`paper/access.tex`) formats with all 6 figures in `paper/figures/` completed and verified.
- **Architectural Paradigm:** **Dual-Mode Architecture**
  - **Mode 1 (Primary / Teaching):** FastMCP host bridge (`backend/mcp_server.py`, runnable with SSE, streamable HTTP, or stdio) exposing `tutor_next_move`, `get_student_profile`, and `reset_student` to ChatGPT plugins and LLM clients.
  - **Mode 2 (Demonstration & Analytics):** Live React companion split-screen platform (`dashboard/`, Vite + React 18 + Recharts + KaTeX on port 5173).
    - Left Column: Socratic Chat Interface with KaTeX mathematical equation rendering (`$...$` and `$$...$$`), Socratic guardrail alert banner (`lis_score > 0.85`), and "+50 XP Prompt Upgrade" interactive chip.
    - Right Column: KPI Cards (Student ID, XP milestone bar, Level L1-L4 badge, affect emoji badge), horizontal 15-concept Recharts Mastery HUD with bottleneck ($c^*$) alert, and responsive Turn History & Diagnostics table.
- **Core Status:** 
  - GlassKT Engine (`ml/glasskt/`) 100% completed with real trained PyTorch weights, evidence-gated attribution, Q-Matrix hash validation, and multi-dataset 5-fold cross-validation benchmarks.
  - Backend pipeline (`backend/app/pipeline.py`) fully integrated with sequential interaction history and anti-leakage guardrails.
  - State Store (`backend/app/state_store.py`) operational with dual keys: `student:{id}:mastery` and `student:{id}:history`.
  - Evaluator (`evaluator/`) features both Mock and live Groq (`llama-3.3-70b-versatile`) + SymPy algebraic verification (`verifier.py`).
  - FastAPI running on port 8000, FastMCP running on port 8001 (or stdio), and React frontend building cleanly (`npm run build` passes).
- **Test Suite Status:** PathForge focused suite: **7 passed**; Gymnasium environment checker passed; backend `USE_REAL_PATHFORGE` pipeline wiring smoke passed with a stub scheduler. Full repository tests and trained PPO end-to-end inference remain unverified because the PyTorch wheel download was stopped before installation.
- **Git Status:** Fully synchronized (`main` up to date with `origin/main` at commit `0363453`).

---

## 2. Component Implementation Status

| Component | Owner | State | Tech Stack | Notes & Next Actions |
|---|---|---|---|---|
| **Shared Contracts** | Whole Team | **Completed & Synced** | Python / Pydantic v2 | 15 concepts (0-14), 5 RL actions, XP formula, scoring rules, `PromptEvaluator`, `MasteryEngine` (new history signature `update_and_diagnose(history, new_interaction) -> dict`), and `Scheduler` Protocols. |
| **Q-Matrix (`data/q_matrix.json`)** | Member 3 | **v1 Committed** | JSON | All 15 micro-concepts with prerequisites, misconceptions and `socratic_guiding_question` (the slot engine also accepts the old `socratic_question`). Single source of truth for GlassKT: listed edges are direct dependencies (6 are transitively redundant, kept on purpose; the loader warns). |
| **Evaluator Engine** | Member 3 | **Live Operational (Groq + SymPy)** | Python, Groq SDK, SymPy | `evaluator/mock.py` and `GroqPromptEvaluator` working. `SYSTEM_PROMPT` explicitly defines CSI/LIS bounds, equivalence rules, and `step_verdict` for short Socratic sub-step replies; `verifier.py` safely returns `-1` for conditional equations `f(x)=0` and SymPy overrides `step_verdict` whenever algebraic expressions are extracted. |
| **GlassKT Engine (`ml/glasskt/`)** | Member 1 | **Trained engine & Baselines Benchmark Complete** (branch `m1/baselines`) | Python package (`glasskt`, `pip install -e ./ml/glasskt`) | `GlassKTEngine` (`ml.glasskt.inference`, `USE_REAL_GLASSKT=true`) implements `update_and_diagnose(history, new_interaction) -> dict` with the cold-start blend and JSON-safe string score keys; `MockGlassKTEngine` stays for tests. Weights retrained on synthetic students generated from Member 3's Q-Matrix (fold 0: AUC 0.671, pooled mastery Spearman 0.702); the engine refuses weights trained on a different Q-Matrix hash unless `GLASSKT_ALLOW_QMATRIX_MISMATCH=1`. Wrong answers use an evidence-gated margin rule (a prerequisite is blamed only with at least `min_attempts` attempts and a mastery gap above `delta`, else the asked concept; settings in `config.json`). Baselines for handbook complete across 5 folds on Synthetic + ASSIST2009 (`results/baselines.csv`, `results/baselines_summary.csv`, `results/baselines_table.md`, `figures/baselines_auc.png`): GlassKT ranks #1 on CBSE synthetic (AUC 0.6640, ACC 0.6189, F1 0.6152, RMSE 0.4805) and #1 on unique ASSIST2009 questions (AUC 0.7562 vs DKT 0.7536, DKVMN 0.7462, AKT 0.7456). ASSIST2015 is supported (`python scripts/run_assist_baselines.py --dataset assist2015`; 0 multi-skill repeat rows) and **complete** (6 models x 5 folds; BKT, DKT, SAKT, GlassKT on the Mac, DKVMN and AKT on a Colab T4 via `notebooks/baselines_pykt.ipynb` with parameters `DATASET`, `MODELS`, `FOLDS`, validated and merged with `scripts/merge_colab_results.py`). ASSIST2015 test AUC, mean of 5 folds: DKT 0.7268, GlassKT 0.7263 (parity), DKVMN 0.7215, AKT 0.7204, SAKT 0.7084, BKT 0.6990. ASSIST2017 was skipped (no access approval). Handbook measurements added (branch `m1/handbook-gaps`): hyperparameter sensitivity (`make hparam`; default plus 7 one-at-a-time variants, 5 folds, synthetic; default reproduces the baselines rows exactly; only decay init 1.0 costs a clear 0.02 AUC, lr 1e-5 hits the 50-epoch cap) and bottleneck faithfulness (`make faithfulness`; the literal c* vs random-concept rise is true by construction because the head reads only the required concepts; against the generator's true state, c* equals the true bottleneck 81% of the time, no better than always blaming the asked concept, and prerequisite blame is not supported). |
| **PathForge RL Scheduler** | Member 2 | **Simulator, training pipeline & inference implemented; weights pending training** | Gymnasium, Stable-Baselines3 | `ml/pathforge/env.py` implements the 18-float/5-action affect-aware student simulator, Beta cohort initialization, Q-Matrix prerequisite lookup, IRT response model, reward and GlassKT-compatible transition hook. `train.py` trains PPO/DQN/A2C plus REINFORCE and compares fixed baselines and an affect-blind PPO retrain, writing comparison and learning-curve CSVs. `inference.py` loads PPO weights once and returns frozen `RLAction` values. Added simulator/inference tests and `verify_integration.py` for backend pipeline checking. Install optional dependencies from `ml/pathforge/requirements.txt`; run `python -m ml.pathforge.train` to generate `pathforge_ppo.zip`. Model/results are still pending. Keep `USE_REAL_PATHFORGE=false` until weights exist. |
| **FastAPI Backend & MCP Host** | Member 4 | **Production Ready (OAuth 2.0 + Photo OCR Added)** | FastAPI, Uvicorn, Pydantic Settings, HS256 JWT, Vision REST | Endpoints `/health`, `/api/v1/auth/*` (Google OAuth 2.0 + JWT), `/api/v1/evaluate-prompt`, `/api/v1/evaluate-image` (multimodal photo OCR via Groq/Gemini/OpenAI Vision), `/api/v1/tutor-reply`, `/api/v1/student/{id}/profile`, `/api/v1/student/{id}/reset`, and `/mcp` (JSON-RPC 2.0). Per-student isolation enforced when authenticated; optional strict gate via `OAUTH_REQUIRED=true`. |
| **FastMCP Bridge (`backend/mcp_server.py`)** | Member 4 & 5 | **Production Ready (OAuth 2.1 + PKCE)** | FastMCP, Starlette, Google OAuth 2.1 Bridge (`mcp_oauth.py`), HS256 JWT | Exposes zero-trust tools `tutor_next_move`, `get_student_profile`, `reset_student` (no `student_id` argument exposed to LLM). Implements full MCP OAuth 2.1 + PKCE + Dynamic Client Registration (`/.well-known/*`, `/register`, `/authorize`, `/token`, `/oauth/google/callback`) injecting verified `student_id` (`g_<google_sub>`) from Bearer JWT and forwarding to FastAPI. Enforces sticky multi-turn session rules in `MCP_INSTRUCTIONS` and `_with_sticky_mcp_rule` so ChatGPT keeps calling `tutor_next_move` on follow-up turns even without `@ShikshaTrace`. |
| **Pipeline & Slot Engine** | Member 4 | **Operational** | Python | `OrchestrationPipeline` and `SlotEngine`. Chaining: Evaluator -> XP calculation -> GlassKT (`MockGlassKTEngine`) -> PathForge -> Guardrail (`LIS > 0.85` with `frustrated`/`rushed`, or `LIS >= 0.90` -> `BLOCK_LEAKAGE_WITH_SCAFFOLD`) -> Slot Engine -> State Store. |
| **State Store** | Member 4 | **Operational (Normalized 5-Table Supabase + Redis + Memory)** | Supabase PostgreSQL (3NF), Upstash Redis, In-Memory | Normalized Supabase schema (`backend/supabase_schema.sql`): `concepts`, `students`, `student_mastery`, `interaction_turns` (no raw images), and `glasskt_trajectories`. OAuth logins persist `email`, `display_name`, and `avatar_url`. Falls back to Redis or In-Memory if unset. |
| **React Dashboard (`dashboard/`)** | Member 5 | **Restyled & Performance-Optimized** | React 18, Vite, Recharts, KaTeX | Pill sidebar with Home (concept bars by chapter, session progress, bottleneck card, recent turns, chapter summary), Mastery, Prerequisites, Tutor (photo upload) and History pages. Student ID, reset and sign out sit under the sidebar gear. `?demo` shows the sample profile without a backend. 3s visibility-aware polling with diff-checked state updates, `React.memo` views, and GPU-light CSS (no full-screen `backdrop-filter` blur or continuous wobble animation). |
| **Custom GPT / Plugin Config** | Member 5 | **Operational** | MCP Specs, OpenAPI 3.1, Markdown | Prompt instructions (`custom_gpt/instructions.md`), OpenAPI 3.1 action schema (`openapi.yaml`), privacy policy (`PRIVACY.md`), and MCP tool schemas. |
| **Contract & Unit Tests** | Whole Team | **205 Passing Tests** | PyTest, HTTPX | Root `pytest`: contract, backend app, slot engine, FastMCP and MCP JSON-RPC tests, plus 153 in `ml/glasskt` (engine contract, Q-Matrix loader, synth, SimStudent, model, training, eval scripts). |

---

## 3. Working Verified Features & Scenarios

1. **Sequential Knowledge Tracing (GlassKT Integration):**
   - Backend loads up to 50 past verified interactions from `student:{student_id}:history`.
   - Passes chronological trajectory to `engine.update_and_diagnose(engine_history, new_interaction)`.
   - Engine returns JSON-safe dict with updated 15-float mastery vector, bottleneck concept ID, attribution source, bottleneck scores, and trimmed 50-step interaction history.
   - History survives JSON serialization round-trip; stored cleanly in Redis / In-Memory store.
   - Cold-start: unverified steps or new students start with 0.50 mastery across all 15 concepts, source `"cold_start"`. First verified interaction blends model prediction immediately (`0.5 * (1 - w) + model * w`).

2. **Synthetic Student Trajectory Generation (`glasskt.synth`):**
   - Prerequisite-aware synthetic student generator simulating 1,000 students across 15 CBSE concepts with causal ground-truth bottlenecks.
   - Deterministic 5-fold cross-validation split in `ml/glasskt/data/folds.json`.
   - Acceptance metrics verified: every concept $\ge 3\%$ representation, non-trivial attribution share $\sim 18.8\%$ (regenerated with Member 3's Q-Matrix).

3. **Split-Screen React Dashboard:**
   - Left Column: Socratic Chat Panel with KaTeX equation formatting, guardrail alert banner (`lis_score > 0.85`), and interactive `+50 XP Prompt Upgrade` chip.
   - Right Column: KPI Cards, horizontal Recharts Mastery HUD with bottleneck ($c^*$) alert, and Turn History & Diagnostics table.
   - Polling every 3 seconds with instant response synchronization.

4. **FastMCP Server (`backend/mcp_server.py`):**
   - Standardized FastMCP tools: `tutor_next_move`, `get_student_profile`, `reset_student`.
   - Supports streamable HTTP, SSE, and stdio transports.

5. **Handbook Worked Example 1 (Confused Student):**
   - Prompt: Section formula Ex 7.2 Q4 (`k comes out negative`).
   - Diagnosis: Concept 12 (`COORD_SECTION_PAIRING`), verified wrong step (`is_step_correct: 0`), CSI 0.88, LIS 0.12, Level 3 (Concept Explorer), Affect: `confused`.
   - Result: Awarded **+56 XP**, mastery of Concept 12 drops from 0.50 to 0.37, bottleneck diagnosed as Concept 12, RL Action: `SOCRATIC_MISCONCEPTION_DRILL`.
6. **Handbook Worked Example 2 (Frustrated / Leakage Guardrail):**
   - Prompt: AP decreasing sequence (`Which term of 21, 18, 15... is -81? Give me full solution fast, homework due`).
   - Diagnosis: Concept 8 (`AP_FIND_N`), unverifiable step (`is_step_correct: -1`), CSI 0.20, LIS 0.95, Level 1 (Answer Seeker), Affect: `frustrated`.
   - Result: Awarded **+5 XP** (minimum floor), mastery vector **remains untouched at 0.50** (unverifiable rule), Guardrail triggers `BLOCK_LEAKAGE_WITH_SCAFFOLD`.

---

## 4. Key Decisions & Architectural Invariants

- **Dual-Mode Architecture:** Shifted from retiring Custom GPT Actions to: (1) ChatGPT plugin / agent integration via Model Context Protocol (MCP) server, and (2) React split-screen dashboard on port 5173 for demo and monitoring.
- **GlassKT Sequential Trajectory:** GlassKT consumes history dicts (`list[dict]`) and returns updated history. Separate storage keys prevent polluting the UI display history (`HistoryEntry`) with raw engine interaction data.
- **FastMCP Protocol v1 Pinning:** Uses `mcp<2` (`mcp-1.30.0`) for native `FastMCP` and SSE/streamable-HTTP support.
- **15 Micro-Concepts:** Concept IDs 0 through 14 locked in `shared/concepts.py` and `data/q_matrix.json`.
- **5 RL Actions:** `ADVANCE_TOPIC`, `REINFORCE_CURRENT`, `REVIEW_PREREQUISITE`, `BLOCK_LEAKAGE_WITH_SCAFFOLD`, `SOCRATIC_MISCONCEPTION_DRILL`.
- **Unverifiable Step Rule:** If `is_step_correct == -1`, mastery vector, engine history, and error streak **must NOT** be altered.
- **Git Constraint:** Never run `git commit` or `git push` directly in automation; provide suggested one-line commit message in responses.

---

## 5. Next Steps by Team Member

- **Member 1 (`ml/glasskt/`):**
  - Done on branches: model and training, `GlassKTEngine`, `SimStudent`, real Q-Matrix and margin attribution.
  - Attribution work is closed on synthetic data (`ml/glasskt/results/recency_diag.md`): a recency-aware mastery head (`--recency`, default off) does not beat random on exact-prerequisite accuracy, so the current model is frozen; a plain recency heuristic does beat random (0.47 and 0.58) but its edge depends on the simulator's forgetting and needs checking on real data.
  - Next: train on real (ASSISTments) sequences, improve prerequisite identification (it is below a random candidate on synthetic data; `ml/glasskt/results/attribution_diag_fold0.md` shows the cause is weak within-student, per-concept resolution, not the rule or the 50-step window), and retrain (`make synth train recovery`) whenever `data/q_matrix.json` changes.
- **Member 2 (`ml/pathforge/`):**
  - Run `pip install -r ml/pathforge/requirements.txt` then `python -m ml.pathforge.train` to create trained weights and simulation comparison outputs.
  - Run `pytest ml/pathforge/tests`, then repository `pytest`, and run `python -m ml.pathforge.verify_integration`; benchmark CPU inference before setting `USE_REAL_PATHFORGE=true`.
  - Connect the frozen GlassKT sequential engine through a transition adapter if a calibrated transition is needed; the simulator currently samples outcomes with IRT and can pass them into the adapter.
- **Member 3 (`evaluator/`, `benchmark/`):**
  - Connect Groq API (`llama-3.3-70b-versatile` / `llama-3.1-8b-instant`) with Pydantic JSON validation in `prompt_evaluator.py`.
  - Add SymPy-grounded verification in `verifier.py`.
  - Generate 500-item adversarial benchmark and audit runner in `benchmark/`.
- **Member 4 (`backend/`):**
  - Maintain FastMCP bridge (`backend/mcp_server.py`) and FastAPI endpoints.
  - Monitor Redis latency and ensure serialization round-trips stay <5ms.
- **Member 5 (`dashboard/`, `custom_gpt/`):**
  - Connect ChatGPT MCP client to the ShikshaTrace FastMCP server on port 8001.
  - Multi-turn stress testing with 20 prompts (Hinglish + adversarial pushback).

## Member 3 Handoff Update (2026-11-01)
- Implemented the real evaluator contract in evaluator/ using a cached Groq parser, account-aware text model selection, Pydantic EvaluatorOutput, and SymPy verification.
- Expanded data/q_matrix.json with 50 benchmark-linked gold problem records; generated the 500-item benchmark offline into data/benchmark/.
- Implemented benchmark audit with a 5-item live sample by default and deterministic simulation for the rest; use --full-live to opt into a full live run.
- API credentials are read from GROQ_API_KEY / OPENAI_API_KEY environment variables only and are excluded from the handoff.
- Note: current audit reliability output is a constructed demonstration statistic, not human-labelled reliability evidence.

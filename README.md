# ShikshaTrace

**A Socratic AI Tutor with Explainable Knowledge Tracing, Adaptive Scheduling, and Answer-Leakage Guardrails**

ShikshaTrace wraps general-purpose LLM chat interfaces (such as ChatGPT via **MCP**) inside a measurable, neuro-symbolic pedagogical control loop. Instead of dumping worked solutions on demand or sycophantically agreeing with wrong student steps, ShikshaTrace diagnoses *how* a student asks, verifies algebraic steps symbolically with **SymPy**, tracks per-concept proficiency with an interpretable causal Transformer (**GlassKT**), selects Socratic moves via **PPO Reinforcement Learning** (**PathForge**), and streams live mastery telemetry to a **React** dashboard.

---

## Key Features

- **Dual-Mode Architecture:**
  - **Mode 1 — Native ChatGPT Plugin (FastMCP + OAuth 2.1):** Exposes zero-trust MCP tools (`tutor_next_move`, `get_student_profile`, `reset_student`) over Streamable HTTP / SSE / stdio with self-hosted **OAuth 2.1 + PKCE + Dynamic Client Registration** bridged to Google OAuth (`HS256 JWT`). Student identity is injected server-side—the LLM never supplies or spoofs a `student_id`.
  - **Mode 2 — Live Telemetry & Standalone Tutor Dashboard (React 18 + Vite):** Real-time 15-concept Mastery HUD, interactive Q-Matrix Prerequisite Graph highlighting the active bottleneck ($c^*$), standalone Socratic Tutor with **KaTeX** rendering and handwritten **photo upload**, Turn History diagnostics, and Light/Dark themes.
- **Hybrid Neuro-Symbolic Evaluator:** Combines Groq LLM intent/effort scoring (**Cognitive Specificity Index `CSI`** and **Leakage-Inducing Score `LIS`**, affect detection, Prompt Levels `L1–L4`, and gamified XP) with deterministic **SymPy** algebraic equivalence verification.
- **GlassKT (Explainable Knowledge Tracing):** Lightweight `103k`-parameter causal Transformer with Rasch difficulty embeddings, learned per-head exponential decay attention, a structured `softmin` prediction head, cold-start blending, and evidence-gated bottleneck attribution ($c^*$) executing in `< 1 ms` on CPU.
- **PathForge (Affect-Aware RL Scheduler):** Gymnasium student environment (`CBSEStudentEnv`) + Stable-Baselines3 **PPO** policy selecting among 5 Socratic actions (`ADVANCE_TOPIC`, `REINFORCE_CURRENT`, `REVIEW_PREREQUISITE`, `BLOCK_LEAKAGE_WITH_SCAFFOLD`, `SOCRATIC_MISCONCEPTION_DRILL`), paired with a hard anti-leakage guardrail and deterministic **Slot Engine**.
- **Multimodal Handwritten Math OCR:** Verbatim handwritten equation transcription (Groq Vision / Gemini Vision / OpenAI Vision fallback) explicitly preserving algebraic and sign mistakes without storing raw images.
- **Normalized 3NF Persistence:** 5-table PostgreSQL schema on **Supabase** (`concepts`, `students`, `student_mastery`, `interaction_turns`, `glasskt_trajectories`) with keep-alive connection pooling and optional Redis / In-Memory fallbacks for offline execution.

---

## Architecture

```mermaid
flowchart TD
    subgraph Clients["Clients (Dual Mode)"]
        A["ChatGPT / MCP Client<br/>(OAuth 2.1 + PKCE)"] -->|"Streamable HTTP / JSON-RPC"| MCP["FastMCP Server<br/>(backend/mcp_server.py :8001)"]
        D["React Dashboard (:5173)<br/>Mastery HUD · Prereq DAG · Tutor · History"]
    end

    subgraph Backend["FastAPI Orchestration Backend (:8000)"]
        direction LR
        V["Vision OCR<br/>(If Photo)"] --> E["Neuro-Symbolic Evaluator<br/>(Groq LLM + SymPy)"]
        E --> G["GlassKT Engine<br/>(15-Concept Mastery & c*)"]
        G --> P["PathForge PPO<br/>(5 Socratic Actions)"]
        P --> S["Guardrail + Slot Engine<br/>(Deterministic Directive)"]
    end

    DB[("3NF State Store<br/>Supabase PostgreSQL / Redis / In-Memory")]

    MCP -->|"Verified Bearer JWT"| Backend
    D <-->|"REST API & 3s Live Poll"| Backend
    Backend <--> DB
    S -->|"pedagogical_instruction + sticky rule"| A
```

---

## Experimental Highlights

| Component | Benchmark / Evaluation | Key Result |
|---|---|---|
| **GlassKT (5-Fold CV)** | Synthetic Prerequisite Data / ASSIST2009 (no repeat rows) / ASSIST2015 | AUC **`0.6640`** (best) / **`0.7562`** (vs DKT `0.7536`) / **`0.7263`** (parity) at **`0.36 ms`** P95 CPU |
| **PathForge PPO (50 Seeds)** | `CBSEStudentEnv` Simulator (50k training steps) | **`0.731`** final mastery & **`40.6`** return (vs `0.617` heuristic / `0.514` DQN) at **`0.06 ms`** P95 CPU |
| **Anti-Leakage & Verification** | 25 SymPy cases + 30-item stratified live English/Hinglish audit | **`25/25`** exact SymPy; **`0.0%`** Hinglish leakage (down from `15.4%` raw LLM); Socratic fidelity `2.97 -> 3.41` |
| **Automated Test Suite** | `pytest` across GlassKT, backend, contract, PathForge, and evaluator | **300+ automated tests** (`backend`, `evaluator`, `ml/glasskt`, `ml/pathforge`, `tests/contract`) |

---

## Quickstart

### Prerequisites
- **Python 3.11+**
- **Node.js 18+**

### 1. Install Dependencies
```bash
# Core backend, evaluator, and GlassKT dependencies
pip install -r requirements.txt
pip install -e ./ml/glasskt

# Optional: PathForge RL training & PPO inference dependencies
pip install -r ml/pathforge/requirements.txt

# React Dashboard
cd dashboard && npm install && cd ..
```

### 2. Run Locally (Zero-Config Offline Mock Mode)
By default, all `USE_REAL_*` flags are `false` and state uses an in-memory store—no API keys or database required to explore the full pipeline:

```bash
# Terminal 1: FastAPI Backend (http://localhost:8000 | OpenAPI docs at /docs)
uvicorn backend.app.main:app --reload --port 8000

# Terminal 2: React Dashboard (http://localhost:5173)
cd dashboard && npm run dev
```

*(Tip: Open `http://localhost:5173/?demo` to preview the dashboard with a populated sample profile without even running the backend.)*

### 3. Run with Live Models, Supabase & ChatGPT MCP
1. Copy `.env.example` to `.env` and fill in your credentials (`GROQ_API_KEY`, `SUPABASE_URL`, `SUPABASE_KEY`, `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `JWT_SECRET`, and optionally `GEMINI_API_KEY` for Vision OCR).
2. Run [backend/supabase_schema.sql](backend/supabase_schema.sql) once in the Supabase SQL Editor to create the 5 normalized tables.
3. Enable real modules in `.env`:
   ```env
   USE_REAL_EVALUATOR=true
   USE_REAL_GLASSKT=true
   USE_REAL_PATHFORGE=true
   MCP_OAUTH_ENABLED=true
   MCP_PUBLIC_URL=https://your-https-domain
   ```
4. Start the FastMCP server (port `8001`) alongside FastAPI (`8000`) and expose port `8001` via an HTTPS reverse proxy (e.g., `ngrok`, Render, or Railway) to connect as a remote MCP plugin in ChatGPT or Claude:
   ```bash
   python -m backend.mcp_server --transport streamable-http --port 8001
   ```

---

## Testing

```bash
# Run full test suite (contract, backend, evaluator, PathForge, and GlassKT)
pytest

# Verify dashboard production build
cd dashboard && npm run build
```

---

## Configuration Reference (`.env.example`)

| Variable | Description |
|---|---|
| `USE_REAL_EVALUATOR`, `USE_REAL_GLASSKT`, `USE_REAL_PATHFORGE` | Toggle real ML/LLM modules vs. deterministic mocks (default `false`) |
| `DEMO_MODE` | Fall back to mocks automatically if a live module or external service fails |
| `SUPABASE_URL`, `SUPABASE_KEY` | Supabase PostgreSQL 3NF persistence (falls back to `REDIS_URL` or in-memory) |
| `GROQ_API_KEY` | Groq API key for prompt evaluation and Socratic reply generation |
| `GEMINI_API_KEY`, `VISION_MODEL` | Vision OCR provider for handwritten photo uploads (`/api/v1/evaluate-image`) |
| `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `JWT_SECRET` | Google OAuth 2.0/2.1 and stateless HS256 JWT authentication |
| `MCP_OAUTH_ENABLED`, `MCP_PUBLIC_URL` | Enable self-hosted OAuth 2.1 + PKCE + DCR for ChatGPT MCP connections |

---

## Repository Structure

```text
ShikshaTrace/
├── backend/            # FastAPI app, orchestration pipeline, Slot Engine, OAuth 2.0/2.1, FastMCP, Vision OCR, Supabase store
├── dashboard/          # React 18 + Vite + Recharts + KaTeX analytics & standalone Socratic tutor UI
├── evaluator/          # Hybrid Groq LLM prompt evaluator & SymPy algebraic verifier
├── ml/
│   ├── glasskt/        # GlassKT PyTorch model, synthetic generator, 5-fold benchmarks & faithfulness ablations
│   └── pathforge/      # CBSEStudentEnv Gymnasium MDP, PPO/A2C/DQN trainer & CPU inference adapter
├── benchmark/          # 500-item bilingual English/Hinglish adversarial leakage & sycophancy audit harness
├── custom_gpt/         # Custom GPT instructions, OpenAPI 3.1 schema, and privacy policy
├── data/               # Locked 15-concept curriculum Q-Matrix (data/q_matrix.json) & benchmark sets
├── shared/             # Frozen Pydantic schemas, constants, concepts, XP/level rules, and Python Protocols
├── docs/               # System handbook and frozen API contract
└── tests/              # Cross-module API contract tests
```

---

## Documentation

- **API Contract:** [docs/api_contract.md](docs/api_contract.md)
- **System Handbook:** [docs/handbook.md](docs/handbook.md)
- **Database Schema:** [backend/supabase_schema.sql](backend/supabase_schema.sql)

---

## Team

Built by **Team 11** (CS Cluster — ISE, CSE & CSE-CY, 2022 Scheme), **RV College of Engineering, Bengaluru**:
- Chiraanth S · Abhijay M S · R V S Nikhil · Prateek Khemka · Charan Gowda K V
- Mentors: Dr. Kavitha S N & Dr. Eleena Mohapatra

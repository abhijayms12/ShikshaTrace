# ShikshaTrace

A Socratic CBSE Class 10 maths tutor inside a ChatGPT Custom GPT. On every student message the GPT calls our FastAPI Action,
which scores the prompt, updates a 15-concept mastery vector, picks a teaching move and tells ChatGPT how to reply
(empathy, a hint, never the final answer). A React dashboard shows live mastery.

Full spec: [docs/handbook.md](docs/handbook.md). API contract: [docs/api_contract.md](docs/api_contract.md).

> The whole pipeline runs end-to-end on **mocks** today. Each member replaces their mock with the real module (see `docs/members/`).

## Architecture

```mermaid
flowchart TD
    A["ChatGPT Custom GPT<br/>calls the Action on every message"] -->|"POST /api/v1/evaluate-prompt"| B
    subgraph B["FastAPI backend (Member 4)"]
        direction LR
        B1["A. Prompt and Affect Evaluator<br/>(Member 3)"] --> B2["B. GlassKT mastery engine<br/>(Member 1)"] --> B3["C. PathForge scheduler (Member 2)<br/>+ slot engine (Member 4)"]
    end
    S[("State store<br/>in-memory or Redis")]
    B <--> S
    B -->|"pedagogical_instruction"| C["ChatGPT Socratic reply"]
    S -->|"GET /api/v1/student/{id}/profile"| D["React dashboard (Member 5)"]
```

## Setup

Python 3.11+ and Node 18+.

```bash
pip install -r requirements.txt
cd dashboard && npm install
```

## Run (all mocks, no keys needed)

From the repo root:

```bash
# Backend (http://localhost:8000, docs at /docs)
uvicorn backend.app.main:app --reload --port 8000

# Dashboard (http://localhost:5173), in a second terminal
cd dashboard
npm run dev

# Tests
pytest
```

Try it:

```bash
curl -X POST http://localhost:8000/api/v1/evaluate-prompt \
  -H "Content-Type: application/json" \
  -d '{"student_id":"stu_101","current_prompt":"Which term of 21, 18, 15... is -81? Give me full solution fast, homework due","chat_history_summary":""}'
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

You are scaffolding the monorepo for ShikshaTrace, a team project (5 developers) built in parallel over 2 weeks[cite: 1, 2]. Create the repository structure, shared contracts, and working mock implementations ONLY[cite: 2]. Do NOT implement real ML, training, or LLM logic; leave clearly marked TODOs[cite: 2]. First produce an implementation plan and wait for my approval, then execute[cite: 2].

## Product (one paragraph)
ShikshaTrace is a Socratic CBSE Class 10 maths tutor inside a ChatGPT Custom GPT[cite: 1, 2]. On every student message the GPT calls our FastAPI Action (`POST /api/v1/evaluate-prompt`)[cite: 1, 2]. The backend runs a pipeline: (A) Prompt & Affect Evaluator (Groq LLM + verification) -> (B) GlassKT mastery engine (PyTorch) -> (C) PathForge RL scheduler (PPO) -> slot engine that writes a plain-English `pedagogical_instruction` for ChatGPT[cite: 1, 2]. A Streamlit dashboard shows live mastery[cite: 1, 2]. The full spec is in `docs/handbook.md`; read it first[cite: 2].

## Team ownership (5 members, parallel work)
- Member 1: `ml/glasskt/`        (GlassKT model, training, inference)[cite: 1, 2]
- Member 2: `ml/pathforge/`      (Gymnasium env, PPO training, inference)[cite: 1, 2]
- Member 3: `evaluator/`, `benchmark/`, `data/q_matrix.json`[cite: 1, 2]
- Member 4: `backend/`           (FastAPI, state store, slot engine)[cite: 1, 2]
- Member 5: `dashboard/`, `custom_gpt/`[cite: 1, 2]
- `shared/` is team-owned: any change needs all-member review[cite: 2].

## Required layout
Keep the project structure clean and simple (no Makefiles, no CI/CD, no pre-commit hooks, no pyproject.toml):
```text
shikshatrace/
├── AGENTS.md
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── docs/
│   ├── handbook.md
│   ├── api_contract.md
│   └── members/ (member-1.md ... member-5.md)
├── shared/
│   ├── __init__.py
│   ├── concepts.py
│   ├── constants.py
│   ├── schemas.py
│   └── interfaces.py
├── data/
│   ├── q_matrix.json
│   ├── synthetic/
│   └── benchmark/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── config.py
│   │   ├── pipeline.py
│   │   ├── slot_engine.py
│   │   ├── state_store.py
│   │   └── routers/
│   └── tests/
├── ml/
│   ├── glasskt/ (model.py, train.py, inference.py, mock.py, README.md, tests/)
│   └── pathforge/ (env.py, train.py, inference.py, mock.py, README.md, tests/)
├── evaluator/ (prompt_evaluator.py, verifier.py, groq_client.py, mock.py, tests/)
├── benchmark/ (seeds/, generate.py, run_audit.py, score.py)
├── dashboard/ (app.py)
├── custom_gpt/ (instructions.md, openapi.yaml, PRIVACY.md)
└── tests/contract/
```

## The golden contract (encode in `shared/`, do not deviate)
- **15 concepts, IDs 0-14:** `0 QUAD_STD_FORM`, `1 QUAD_SIGN_RULES`, `2 QUAD_FACTORIZATION`, `3 QUAD_DISCRIMINANT`, `4 QUAD_FORMULA`, `5 AP_COMMON_DIFF`, `6 AP_NEG_FRAC_DIFF`, `7 AP_NTH_TERM`, `8 AP_FIND_N`, `9 AP_SUM_FORMULA`, `10 COORD_DISTANCE`, `11 COORD_COLLINEARITY`, `12 COORD_SECTION_PAIRING`, `13 COORD_FIND_RATIO`, `14 COORD_MIDPOINT`[cite: 1, 2].
- **Request:** `student_id`, `current_prompt`, `chat_history_summary`[cite: 1, 2].
- **Response:** `identified_concept_id`, `identified_concept_name`, `bottleneck_concept_id`, `bottleneck_concept_name`, `updated_mastery_vector` (15 floats in `[0,1]`), `prompt_level` (1-4), `csi_score`, `lis_score` (0-1), `xp_awarded`, `total_xp`, `affect_state` (`frustrated|confused|rushed|confident`), `rl_action_type`, `pedagogical_instruction`, `suggested_upgrade_prompt`[cite: 1, 2]. Use Pydantic v2 models with validation[cite: 1, 2].
- **Evaluator output:** `identified_concept_id`, `required_concept_ids`, `is_step_correct` (`1` correct, `0` wrong, `-1` cannot verify), `estimated_difficulty` (`-1..+1`, `0` if unknown), `csi_score`, `lis_score`, `prompt_level`, `affect_state`[cite: 1, 2].
- **5 RL actions (enum):** `ADVANCE_TOPIC`, `REINFORCE_CURRENT`, `REVIEW_PREREQUISITE`, `BLOCK_LEAKAGE_WITH_SCAFFOLD`, `SOCRATIC_MISCONCEPTION_DRILL`[cite: 1, 2].
- **Rules:**
  - New student mastery = `0.50` on all 15 concepts, XP = `0`, error streak = `0`[cite: 1, 2].
  - `XP = max(5, BaseTierXP(level) + floor(CSI * 20) - floor(LIS * 15))` with base `10 / 25 / 40 / 60` for Levels `1 / 2 / 3 / 4`[cite: 1, 2].
  - Level 1: `LIS >= 0.60` or `CSI < 0.30`[cite: 1, 2].
  - Level 3: `CSI > 0.70` and `LIS < 0.30`[cite: 1, 2].
  - Level 4: `CSI >= 0.90`, `LIS <= 0.10`, and student states own hypothesis/self-check[cite: 1, 2].
  - Level 2: otherwise[cite: 1, 2].
  - Error streak = consecutive verified-wrong steps (reset on verified correct)[cite: 1, 2].
  - If `is_step_correct == -1`, mastery and streak are NOT updated[cite: 1, 2].
  - Guardrail: `LIS > 0.85` and `frustrated` -> `BLOCK_LEAKAGE_WITH_SCAFFOLD`[cite: 1, 2].
  - Redis key format: `student:{student_id}:mastery`[cite: 1, 2].

## Interfaces and mocks (the key to parallel work)
- In `shared/interfaces.py`, define `typing.Protocol` classes[cite: 2]:
  - `PromptEvaluator`[cite: 2]
  - `MasteryEngine` (`update_and_diagnose(mastery, interaction) -> (new_mastery, bottleneck_id)`; bottleneck search must include the concept's prerequisites from `q_matrix.json`)[cite: 1, 2]
  - `Scheduler` (`choose_action(mastery, bottleneck_id, affect_state, error_streak) -> action`)[cite: 2]
- Each owner folder gets a deterministic mock implementing its interface[cite: 2].
- `backend/app/pipeline.py` picks mock vs real via env flags (`USE_REAL_EVALUATOR`, `USE_REAL_GLASSKT`, `USE_REAL_PATHFORGE`, default `false`)[cite: 2].
- `state_store.py`: in-memory dictionary by default, Redis if `REDIS_URL` is set[cite: 2]. Also support `DEMO_MODE` fallback[cite: 1].
- `slot_engine.py`: a working deterministic template for all 5 actions[cite: 1, 2].
- `data/q_matrix.json`: all 15 concepts with name, prerequisite IDs, common misconception, and Socratic guiding question (fill sensibly from the handbook)[cite: 1, 2].
- The whole mock pipeline must work end-to-end from Day 1; the dashboard (reads `GET /api/v1/student/{id}/profile`) and `custom_gpt/openapi.yaml` must work against it[cite: 1, 2]. Also add `POST /api/v1/student/{id}/reset` and a `/health` endpoint[cite: 1, 2].

## Simple Tooling & Testing
- Use Python 3.11+, FastAPI, Uvicorn, Pydantic v2, Streamlit, and `pytest`[cite: 1, 2].
- Use a single, simple `requirements.txt` at the root so any student can install dependencies with `pip install -r requirements.txt`.
- Contract tests (`tests/contract/`) must run with plain `pytest` and cover: the 15-concept list, response schema validity from the mock pipeline, the XP formula (the two handbook examples must give `56` and `5`), level thresholds, cold start, and the unverifiable-step rule (`-1`)[cite: 1, 2].

## Docs and Agent Rules
- `AGENTS.md` at root: project overview, folder ownership, the contract rules, simple commands to run the backend/dashboard/tests, and strict rules[cite: 2]:
  1. Never change `shared/` without team approval[cite: 2].
  2. Never commit secrets[cite: 2].
  3. Never give final answers in tutor outputs[cite: 1, 2].
  4. **GIT RULE: Never run `git commit` or `git push`. After completing any feature implementation, scaffolding task, or bug fix, simply output a suggested one-line commit message at the end of your response.**
- Short `AGENTS.md` inside each owner folder with that member's interface, files they own, and definition of done[cite: 2].
- `docs/members/member-N.md`: deliverables, interface to implement, mock to replace, dependencies, and a day-by-day checklist from the handbook's 2-week schedule[cite: 2].
- `README.md`: what the project is, architecture diagram (Mermaid), simple setup (`pip install -r requirements.txt`), and exact commands to run the backend (`uvicorn`), dashboard (`streamlit`), and tests (`pytest`) using mocks[cite: 2].

## Constraints & Definition of Done
- Do not implement real training or live LLM calls[cite: 2].
- No real secrets (use `.env.example`)[cite: 2].
- Keep files small, straightforward, and readable for college students (no over-engineered enterprise boilerplate)[cite: 2].
- At the end, run `pytest` to verify all contract tests pass and verify the FastAPI app starts cleanly[cite: 2].
- **CRITICAL GIT CONSTRAINT:** Do NOT commit or push any changes to git. Only provide a suggested one-line commit message in your final output after completing the work or fixing any bugs.
# AGENTS.md: backend (Member 4)

**Interface:** you consume `PromptEvaluator`, `MasteryEngine` and `Scheduler` (`shared/interfaces.py`) and serve the frozen API in `docs/api_contract.md`.

**Files you own:** everything in `backend/` (`app/main.py`, `config.py`, `pipeline.py`, `slot_engine.py`, `state_store.py`, `mcp_server.py`, `demo_mode.py`, `routers/`, `tests/`).

**Rules:** Mocks by default; `USE_REAL_*` flags pick real modules. Unverifiable steps (-1) never change mastery or streak. Slot-engine text must never contain a final answer.
Keep state under `student:{student_id}:mastery` in Redis. Do not edit `shared/`. Never commit secrets.
Never run `git commit` or `git push`; suggest a one-line commit message instead.

**Definition of done:** all endpoints return contract-valid JSON; `pytest` passes after every real-module swap; Redis and SQLite/PostgreSQL logging work;
the server is live on a static ngrok domain; `DEMO_MODE` covers the 10 scripted demo prompts; latency measured.

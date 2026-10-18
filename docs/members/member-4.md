# Member 4: Backend, Database and Slot Engine

**Folder:** `backend/`. Spec: handbook section "Member 4".

## Deliverables
- FastAPI server (`backend/app/main.py`) live over ngrok from Day 1-2.
- Redis and PostgreSQL (or SQLite) persistence; full interaction logs.
- Slot engine plus concept registry; OpenAPI 3.1 spec for Member 5 (`custom_gpt/openapi.yaml`, ngrok URL in `servers`).
- Latency and throughput measurements.

## Interface
You consume `PromptEvaluator`, `MasteryEngine` and `Scheduler` and serve:
`POST /api/v1/evaluate-prompt`, `GET /api/v1/student/{id}/profile`, `POST /api/v1/student/{id}/reset`, `GET /health`.

## Mock to replace
Already working with mocks. Your job is to swap in real modules one at a time via `USE_REAL_EVALUATOR`, `USE_REAL_GLASSKT`, `USE_REAL_PATHFORGE`,
and to replace the in-memory store with Redis (`REDIS_URL`; key `student:{student_id}:mastery`) plus SQLite/PostgreSQL logs.

## Dependencies
- Needs Members 1, 2 and 3 model files (use mocks until Day 4).
- Needed by Member 5 (live ngrok URL and OpenAPI spec).

## Checklist
- [ ] **Days 1-2:** run the mock server over a static ngrok domain; give the URL and spec to Member 5.
- [ ] **Days 3-4:** Redis state, SQLite/PostgreSQL logging; refine slot-engine templates.
- [ ] **Day 4:** swap in Member 3's evaluator; run `pytest` after the swap.
- [ ] **Day 5:** swap in Member 1's GlassKT; `pytest`.
- [ ] **Day 6:** swap in Member 2's scheduler; `pytest`.
- [ ] **Days 7-10:** integration check; Groq cache by prompt hash with backoff; extend `DEMO_MODE` to the 10 scripted demo prompts.
- [ ] **Days 11-14:** latency P50/P95/P99 per component, throughput, Redis hit ratio; freeze.

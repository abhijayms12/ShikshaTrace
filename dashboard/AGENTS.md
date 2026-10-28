# AGENTS.md: dashboard (Member 5)

**Interface:** the dashboard only reads `GET /api/v1/student/{id}/profile` (shape: `StudentProfile` in `shared/schemas.py`) and may call `POST .../reset`.

**Files you own:** `dashboard/` (React + Vite; `src/App.jsx`, `src/components/`, `src/mockProfile.js`) and `custom_gpt/` (`instructions.md`, `openapi.yaml`, `PRIVACY.md`).

**Rules:** Refresh every 3 seconds. Mastery colours: green >= 0.85, amber 0.50-0.84, red < 0.50, bottleneck highlighted. Concept names come from `data/q_matrix.json`.
Keep the offline fallback in `src/mockProfile.js`. Do not edit `shared/`. Never run `git commit` or `git push`; suggest a one-line commit message instead.

**Definition of done:** KPI cards, 15-concept HUD, prerequisite graph and XP history work against the live backend; `npm run build` passes;
the ChatGPT plugin (via MCP server or Action) calls the evaluation pipeline on every message and never reveals answers; the privacy page is public.

**Commands:** `cd dashboard && npm install && npm run dev` (proxy to `localhost:8000`).

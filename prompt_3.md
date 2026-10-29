You are implementing Phase B (Part 5: React Split-Screen Platform & Host Integration) for the ShikshaTrace monorepo.
The backend (Part 4) is fully functional and running locally at http://localhost:8000.

Read the specifications in `docs/handbook.md` (or `ShikshaTrace_Team_Handbook_v2.md`), `shared/schemas.py`, and `shared/concepts.py` before writing code.

### Core Objective
Implement the complete, production-ready React companion dashboard under `dashboard/` and the host MCP bridge under `backend/mcp_server.py`. The dashboard must feature a split-screen interface: an interactive Socratic chat on the left and a live Recharts Mastery HUD + XP tracker on the right, connecting directly to FastAPI.

### Specific Files to Implement / Wire Up:

1. `dashboard/src/api/client.js`:
   - Create typed fetch helper methods calling FastAPI:
     - `evaluatePrompt(studentId, prompt, historySummary)`: POST `/api/v1/evaluate-prompt`
     - `getStudentProfile(studentId)`: GET `/api/v1/student/{studentId}/profile`
     - `resetStudent(studentId)`: POST `/api/v1/student/{studentId}/reset`
   - Handle backend connection failures gracefully with user-friendly error banners.

2. `dashboard/src/components/KPICards.jsx`:
   - Render:
     - Student ID selector/input with a "Reset Session" button.
     - Total Prompt XP progress bar.
     - Current Prompt Level Badge (Levels 1 to 4: Answer Seeker, Step Clarifier, Concept Explorer, Socratic Master).
     - Live Affect State Badge with emoji indicator (frustrated ⚠️, confused 🤔, rushed ⏳, confident 🌟).

3. `dashboard/src/components/MasteryHUD.jsx`:
   - Use `recharts` to render a horizontal `BarChart` of the 15 CBSE Class 10 Math concepts (IDs 0–14).
   - Apply dynamic color fills:
     - Green (`#22c55e`) for mastery >= 0.85
     - Amber (`#f59e0b`) for 0.50 <= mastery < 0.84
     - Red (`#ef4444`) for mastery < 0.50
   - Prominently highlight `bottleneck_concept_id` ($c^*$) with an alert badge or indicator.

4. `dashboard/src/components/HistoryTable.jsx`:
   - Render a responsive table tracking turn history:
     - Timestamp, Raw Prompt snippet, Concept Tag, CSI score, LIS score, Assigned Level, and Earned XP.

5. `dashboard/src/components/ChatPanel.jsx`:
   - Render conversation messages (user on right, assistant on left).
   - Render mathematical equations using KaTeX (`$math$` and `$$display$$`).
   - Socratic Guardrail Banner: Display an alert whenever `lis_score > 0.85` or action is `BLOCK_LEAKAGE_WITH_SCAFFOLD`.
   - Prompt Upgrade Chip: Display an interactive button showing `suggested_upgrade_prompt` (`"+50 XP Prompt Upgrade"`). Clicking it must populate the chat input box.

6. `dashboard/src/App.jsx`:
   - Assemble the 2-column split-screen layout (Left: `ChatPanel`, Right: `KPICards`, `MasteryHUD`, `HistoryTable`).
   - Poll `GET /api/v1/student/{id}/profile` every 3 seconds or update state immediately when a message returns.

7. `backend/mcp_server.py`:
   - Implement the FastMCP server using `mcp.server.fastmcp.FastMCP`.
   - Expose tool `tutor_next_move(student_id, current_prompt, chat_history_summary)` returning the validated JSON response from the pipeline orchestrator.
   - Configure transport to support streamable HTTP / SSE.

### Constraints & Verification:
- Do NOT break or modify existing contracts in `shared/`.
- Ensure all components handle null or loading states cleanly during initial student cold start.
- STRICT GIT CONSTRAINT: Do NOT run `git commit` or `git push`. Output a single-line commit message suggestion at the very end of your response.
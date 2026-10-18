# Member 5: Custom GPT and Analytics Dashboard

**Folders:** `dashboard/` (React + Vite), `custom_gpt/`. Spec: handbook section "Member 5".

## Deliverables
- Custom GPT named **ShikshaTrace: CBSE Class 10 Math Companion** with the backend Action attached (`custom_gpt/instructions.md`, `openapi.yaml`).
- React dashboard refreshing every 3 seconds: KPI cards, 15-concept mastery HUD, prerequisite graph, prompt XP history.
- Public privacy page (`custom_gpt/PRIVACY.md` on GitHub Pages).
- Pilot results from 5-10 real students.

## Interface
The dashboard reads `GET /api/v1/student/{id}/profile` (`StudentProfile`). The GPT calls `evaluate_student_prompt` (`POST /api/v1/evaluate-prompt`).

## Mock to replace
The dashboard already works against the mock backend and has an offline fallback (`dashboard/src/mockProfile.js`). Replace the instructions' TODOs
after stress-testing and swap the ngrok placeholder in `openapi.yaml`.

## Dependencies
- Needs Member 4's ngrok URL and OpenAPI spec (mock JSON until Day 3).
- Needed by Member 3: exact GPT system prompt by Day 2; helps label the 100-prompt test set.

## Checklist
- [ ] **Days 1-2:** configure the GPT with the five rules; send the final system prompt to Member 3 (Day 2); dashboard against mock data.
- [ ] **Day 3:** connect the dashboard to the live backend; connect the Action in the GPT editor.
- [ ] **Days 3-6:** stress-test with 20 varied messages (Hinglish, pushback); tighten instructions until the Action is always called and answers never leak.
- [ ] **Days 7-10:** multi-turn chats beside the live dashboard; publish the privacy page; label prompts independently of Member 3.
- [ ] **Days 11-14:** run the 5-10 student pilot; record levels, CSI, LIS and usability notes; record the 3-minute split-screen backup demo.

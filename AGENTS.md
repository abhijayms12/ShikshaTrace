# AGENTS.md

Rules for AI agents and humans working in this repo.

## Project overview
ShikshaTrace is a Socratic CBSE Class 10 maths tutor in a ChatGPT Custom GPT. The GPT calls `POST /api/v1/evaluate-prompt` on every
message. The backend runs: evaluator (Groq) -> GlassKT mastery engine (PyTorch) -> PathForge scheduler (PPO) -> slot engine, and
returns a `pedagogical_instruction`. A React dashboard shows live mastery. Spec: `docs/handbook.md`.

## Folder ownership
| Folder | Owner |
|---|---|
| `ml/glasskt/` | Member 1 |
| `ml/pathforge/` | Member 2 |
| `evaluator/`, `benchmark/`, `data/q_matrix.json` | Member 3 |
| `backend/` | Member 4 |
| `dashboard/`, `custom_gpt/` | Member 5 |
| `shared/` | Whole team, all-member review for any change |

Each owner folder has its own short `AGENTS.md`. Stay inside your folder.

## Contract rules (see `docs/api_contract.md`)
- 15 concepts, IDs 0-14 (`shared/concepts.py`). 5 RL actions (`shared/constants.py`).
- New student: mastery 0.50 on all 15 concepts, XP 0, error streak 0.
- `XP = max(5, BaseTierXP(level) + floor(CSI*20) - floor(LIS*15))`, base 10/25/40/60. Use `shared.constants.compute_xp`.
- Level 1: `LIS >= 0.60` or `CSI < 0.30`. Level 3: `CSI > 0.70` and `LIS < 0.30`.
  Level 4: `CSI >= 0.90`, `LIS <= 0.10` and the student states a hypothesis. Level 2: otherwise.
- Error streak = consecutive verified-wrong steps; reset on a verified correct step.
- `is_step_correct == -1` (cannot verify): mastery and streak are NOT updated.
- Guardrail: `LIS > 0.85` and `frustrated` -> `BLOCK_LEAKAGE_WITH_SCAFFOLD`.
- Redis key: `student:{student_id}:mastery`.
- Real modules implement the Protocols in `shared/interfaces.py` and replace mocks behind the `USE_REAL_*` flags.

## Commands (from the repo root)
```bash
pip install -r requirements.txt
uvicorn backend.app.main:app --reload --port 8000     # backend
cd dashboard && npm install && npm run dev            # dashboard (React + Vite)
pytest                                                 # all tests, including tests/contract/
```

## Strict rules
1. Never change `shared/` without team approval.
2. Never commit secrets. Use `.env.example` for variable names only.
3. Never give final answers in tutor outputs.
4. **GIT RULE: Never run `git commit` or `git push`. After completing any feature implementation, scaffolding task, or bug fix, simply output a suggested one-line commit message at the end of your response.**
5. **STATE PERSISTENCE: Always update `PROJECT_STATE.md` in the root of the repository whenever modifying the project or adding a new feature, so future agents have up-to-date context.**

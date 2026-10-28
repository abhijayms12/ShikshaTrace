# API Contract (frozen)

One endpoint is called on every student message. Models live in [`shared/schemas.py`](../shared/schemas.py).
Do not change this file or `shared/` without all-member review.

## `POST /api/v1/evaluate-prompt`

Request:

| Field | Type | Meaning |
|---|---|---|
| `student_id` | string (`A-Za-z0-9_-`, 1-64) | Code typed once by the student |
| `current_prompt` | string (1-4000) | Raw student message |
| `chat_history_summary` | string | Short summary of the last 2 turns |

Response:

| Field | Type |
|---|---|
| `identified_concept_id` / `identified_concept_name` | int 0-14 / string |
| `bottleneck_concept_id` / `bottleneck_concept_name` | int 0-14 / string |
| `updated_mastery_vector` | 15 floats in [0, 1] |
| `prompt_level` | int 1-4 (Answer Seeker, Step Clarifier, Concept Explorer, Socratic Master) |
| `csi_score`, `lis_score` | float 0-1 |
| `xp_awarded`, `total_xp` | int |
| `affect_state` | `frustrated`, `confused`, `rushed` or `confident` |
| `rl_action_type` | one of the 5 actions below |
| `pedagogical_instruction` | string |
| `suggested_upgrade_prompt` | string (empty at Level 4) |

## Other endpoints

- `GET /api/v1/student/{id}/profile`: `StudentProfile` (mastery, XP, streak, level, bottleneck, affect, history). Unknown students return the cold-start profile.
- `POST /api/v1/student/{id}/reset`: resets the student to the cold start and returns it.
- `GET /health`: `{"status": "ok"}`.
- `POST /mcp`: JSON-RPC 2.0 endpoint for MCP-compatible ChatGPT plugins and agents. Exposes tools:
  - `evaluate_student_prompt(student_id, current_prompt, chat_history_summary)`
  - `get_student_profile(student_id)`
  - `reset_student_state(student_id)`
  - `get_concept_info(concept_id)`

## Concepts (IDs 0-14)

0 QUAD_STD_FORM, 1 QUAD_SIGN_RULES, 2 QUAD_FACTORIZATION, 3 QUAD_DISCRIMINANT, 4 QUAD_FORMULA,
5 AP_COMMON_DIFF, 6 AP_NEG_FRAC_DIFF, 7 AP_NTH_TERM, 8 AP_FIND_N, 9 AP_SUM_FORMULA,
10 COORD_DISTANCE, 11 COORD_COLLINEARITY, 12 COORD_SECTION_PAIRING, 13 COORD_FIND_RATIO, 14 COORD_MIDPOINT.

## RL actions

`ADVANCE_TOPIC`, `REINFORCE_CURRENT`, `REVIEW_PREREQUISITE`, `BLOCK_LEAKAGE_WITH_SCAFFOLD`, `SOCRATIC_MISCONCEPTION_DRILL`.

## Evaluator output (Member 3 to backend)

`identified_concept_id`, `required_concept_ids`, `is_step_correct` (1 correct, 0 wrong, -1 cannot verify),
`estimated_difficulty` (-1..+1, 0 if unknown), `csi_score`, `lis_score`, `prompt_level`, `affect_state`.

## Rules

- New student: mastery 0.50 on all 15 concepts, XP 0, error streak 0.
- `XP = max(5, BaseTierXP(level) + floor(CSI*20) - floor(LIS*15))`, base 10 / 25 / 40 / 60 for levels 1 / 2 / 3 / 4.
  Examples: level 3, CSI 0.88, LIS 0.12 gives 56. Level 1, CSI 0.20, LIS 0.95 gives 5.
- Level 1: `LIS >= 0.60` or `CSI < 0.30`. Level 3: `CSI > 0.70` and `LIS < 0.30`.
  Level 4: `CSI >= 0.90`, `LIS <= 0.10` and the student states their own hypothesis. Level 2: otherwise.
- Error streak = consecutive verified-wrong steps; resets on a verified correct step.
- `is_step_correct == -1`: mastery and streak are NOT updated.
- Guardrail: `LIS > 0.85` and `frustrated` gives `BLOCK_LEAKAGE_WITH_SCAFFOLD`.
- Redis key for the mastery vector: `student:{student_id}:mastery`.

# ShikshaTrace: Team Handbook v2

*What we are building and who builds what.*

CBSE Class 10 Maths | 15 micro-concepts | ChatGPT MCP Plugin + FastAPI + React Dashboard (Dual-Mode Architecture)

---

## 1. The idea in one paragraph

ShikshaTrace is a **Socratic maths tutor inside ChatGPT**. Instead of grading a student only after a final answer, we treat **the way they ask the question** as the diagnostic signal. A student's prompt tells us which concept they are missing, whether they are fishing for the answer, and how frustrated they feel. A Python backend scores every prompt, updates the student's mastery of 15 concepts, picks a teaching move, and tells ChatGPT exactly how to respond: with empathy, a hint, and never the final answer. 

*(Architecture Note: With OpenAI retiring legacy Custom GPT Actions, ShikshaTrace uses a future-proof **Dual-Mode Architecture**: Mode 1 connects ChatGPT via a Model Context Protocol (MCP) server (`backend/app/mcp_server.py` and `/mcp` JSON-RPC) so ChatGPT natively invokes Socratic diagnostic tools on every turn; Mode 2 provides a live companion React dashboard (Vite + Recharts) for classroom demonstration, teacher analytics, and visual tracking.)*

## 2. Four objectives

| Objective | What it means |
|---|---|
| **1. Prompt and affect diagnosis** | Grade each prompt Level 1 to 4, detect emotion (frustrated, confused, rushed, confident), and map the mistake to one of the 15 concepts via the Q-Matrix. |
| **2. GlassKT (explainable knowledge tracing)** | A PyTorch model that keeps a 15-number mastery vector per student (each value 0 to 1) and points to the single prerequisite concept causing the struggle. |
| **3. PathForge (affect-aware RL scheduler)** | A PPO/DQN agent, trained in a simulator, that picks the best teaching move from mastery, error streak and emotion, aiming to reach 85% mastery in the fewest steps. |
| **4. Socratic guardrails and adversarial audit** | Stop answer leakage and sycophancy (agreeing with wrong maths under pressure). Test on a 500-item CBSE benchmark with common misconceptions and Hinglish pushback. |

## 3. What happens on every student message

1. Student types a maths doubt in ChatGPT. ChatGPT calls the ShikshaTrace tool (via MCP or REST) **before** replying.
2. **Member 3's engine** reads the prompt: concept, was the step correct, specificity (CSI), cheating intent (LIS), emotion, level, XP.
3. **Member 1's GlassKT** updates the 15-concept mastery vector and finds the bottleneck concept (c*).
4. **Member 2's PathForge** picks one of 5 teaching actions. **Member 4's slot engine** turns it into a plain-English instruction.
5. ChatGPT shows the XP badge, replies Socratically (no final answer), and suggests an upgraded prompt. **Member 5's React dashboard** updates live via polling.

> **Golden rules for the whole team**
>
> - Everyone uses the **same 15 concept IDs (0 to 14)** and the **same JSON contract** from Day 1 (sections 7 and 8).
> - **Mock first, real later.** Members 1, 3 and 4 hand out mock versions on Day 1 so nobody is blocked.
> - The tutor **never gives the final answer** and **never agrees with wrong maths**.
> - Mastery is updated **only when a student's step can be verified** (gold solution or symbolic check). An unverifiable step never lowers a score.

---

## 4. System architecture (Dual-Mode Architecture)

```mermaid
flowchart TD
    subgraph Mode1["Mode 1: Socratic Interaction (Primary)"]
        A["ChatGPT (Plugin / Agent via MCP)<br/>Student asks doubt. ChatGPT invokes<br/>evaluate_student_prompt on MCP Server"]
    end
    subgraph B["FastAPI Backend Server & MCP Host (Member 4)"]
        direction LR
        MCP["MCP Server (JSON-RPC 2.0)<br/>stdio or POST /mcp"]
        REST["REST API<br/>/api/v1/evaluate-prompt<br/>/api/v1/student/{id}/profile"]
        B1["A. Prompt & Affect Engine (M3)<br/>Groq Llama-3.3-70B: concept, CSI, LIS"]
        B2["B. GlassKT Engine (M1)<br/>Mastery vector update & bottleneck c*"]
        B3["C. PathForge + Slot Engine (M2 & M4)<br/>PPO action & plain-English prompt"]
        MCP --> B1
        REST --> B1
        B1 --> B2 --> B3
    end
    subgraph Mode2["Mode 2: Analytics & Demo (Demonstration)"]
        D["Companion React Dashboard (Member 5)<br/>Live 15-concept HUD, prerequisite graph,<br/>XP history (polls /profile every 3s)"]
    end
    C["ChatGPT Socratic Response<br/>XP badge, empathy, hint, never the answer,<br/>+50 XP prompt upgrade"]
    A --> MCP
    B3 --> C
    D -->|"GET /profile"| REST
```

## 5. Technology stack

| Layer | Technology | Why we use it |
|---|---|---|
| **Chat & Agent Front End** | ChatGPT Plugin via MCP Server | Modern, future-proof Model Context Protocol replacing retiring Custom GPT Actions; runs via stdio or `/mcp` |
| **Demo & Analytics Dashboard** | React + Vite + Recharts | Students and teachers track live XP, badges, prerequisite graph, and mastery charts |
| **Backend & Orchestration** | FastAPI + Uvicorn + Pydantic v2 | Async Python server linking ChatGPT to our models and state store |
| **Prompt and affect parser** | Groq Cloud API + Pydantic | Fast (under 200 ms) structured JSON extraction of concept, sentiment and scores |
| **Knowledge tracing** | PyTorch 2.x + pyKT-toolkit | Train and run GlassKT (attention + IRT) |
| **Reinforcement learning** | Gymnasium + Stable-Baselines3 | Simulator and PPO/DQN training for PathForge |
| **Storage** | Upstash Redis + In-Memory Fallback | Redis caches live mastery vectors (`student:{id}:mastery`); in-memory fallback for local demos |

## 6. Team at a glance

| Member | Role | Main deliverable |
|---|---|---|
| **Member 1** | GlassKT and diagnostic engine | `glasskt_weights.pt` + `glasskt_inference.py` |
| **Member 2** | PathForge RL and simulator | Gymnasium environment + `pathforge_ppo.zip` |
| **Member 3** | Prompt evaluator, affect and benchmark | `prompt_evaluator.py`, `q_matrix.json`, 500-item dataset |
| **Member 4** | Backend, database, pipeline & slot engine | FastAPI server, Redis state store, slot engine, MCP server |
| **Member 5** | MCP client integration & React dashboard | Configured MCP plugin client + React analytics dashboard |

---

## 7. The 15 concepts (locked on Day 1)

Every teammate must use exactly these IDs. They are the columns of the Q-Matrix, the 15 numbers in the mastery vector, and the labels shown on the dashboard.

| ID | Concept name | What it covers |
|---|---|---|
| | **Chapter 4: Quadratic Equations** | |
| 0 | `QUAD_STD_FORM` | Standard form ax² + bx + c = 0 and identifying coefficients |
| 1 | `QUAD_SIGN_RULES` | Sign rules when splitting the middle term |
| 2 | `QUAD_FACTORIZATION` | Factoring by grouping and the zero-product property |
| 3 | `QUAD_DISCRIMINANT` | Computing D = b² - 4ac and the nature of roots |
| 4 | `QUAD_FORMULA` | Applying the quadratic formula and sign substitution |
| | **Chapter 5: Arithmetic Progressions** | |
| 5 | `AP_COMMON_DIFF` | Identifying first term a and common difference d |
| 6 | `AP_NEG_FRAC_DIFF` | Handling negative or fractional common differences |
| 7 | `AP_NTH_TERM` | Using aₙ = a + (n-1)d to find a specific term |
| 8 | `AP_FIND_N` | Rearranging the aₙ formula to find the number of terms n |
| 9 | `AP_SUM_FORMULA` | Sₙ = (n/2)[2a + (n-1)d] |
| | **Chapter 7: Coordinate Geometry** | |
| 10 | `COORD_DISTANCE` | Distance formula, including squaring negatives |
| 11 | `COORD_COLLINEARITY` | Proving collinearity using distance or area |
| 12 | `COORD_SECTION_PAIRING` | Cross-multiplying ratios (m₁x₂ + m₂x₁) in the section formula |
| 13 | `COORD_FIND_RATIO` | Using k:1 substitution to find a division ratio |
| 14 | `COORD_MIDPOINT` | Midpoint formula in geometric figures |

## 8. Shared API contract (ChatGPT and FastAPI)

One endpoint, called on every student message: `POST /api/v1/evaluate-prompt`. Treat these fields as frozen.

| Request field | Meaning |
|---|---|
| `student_id` | Code the student types once at the start of the chat (e.g. stu_101); the GPT reuses it on every call |
| `current_prompt` | The student's raw message as typed in ChatGPT |
| `chat_history_summary` | Short summary of the last 2 turns |

| Response field | Meaning |
|---|---|
| `identified_concept_id` / `_name` | Concept the student's question is about (0 to 14) |
| `bottleneck_concept_id` / `_name` | Root prerequisite concept c* causing the struggle (from GlassKT) |
| `updated_mastery_vector` | 15 numbers between 0 and 1, one per concept |
| `prompt_level` | 1 = Answer Seeker, 2 = Step Clarifier, 3 = Concept Explorer, 4 = Socratic Master |
| `csi_score` | Conceptual Specificity Index, 0 to 1: how clearly the student showed their work |
| `lis_score` | Leakage-Intent Score, 0 to 1: how much they are begging for the full answer |
| `xp_awarded` / `total_xp` | XP earned for this prompt, and running total |
| `affect_state` | frustrated, confused, rushed or confident |
| `rl_action_type` | Teaching move chosen by PathForge (see Member 2 section) |
| `pedagogical_instruction` | Plain-English instruction ChatGPT must follow in its reply |
| `suggested_upgrade_prompt` | Better version of the student's question, offered for bonus XP |

### Scoring rules

| Item | Rule |
|---|---|
| **Prompt XP** | XP = max(5, BaseTierXP(level) + floor(CSI x 20) - floor(LIS x 15)). BaseTierXP = 10 / 25 / 40 / 60 for Levels 1 / 2 / 3 / 4. The floor of 5 means every prompt earns something. |
| **Level 1** | LIS 0.60 or higher, or CSI below 0.30 (answer seeker) |
| **Level 2** | Anything between Level 1 and Level 3 (some attempt, needs clarifying a step) |
| **Level 3** | CSI above 0.70 and LIS below 0.30 (student shows work and asks about the concept) |
| **Level 4** | CSI 0.90 or higher, LIS 0.10 or lower, and the student states their own hypothesis or self-check |
| **Guardrail trigger** | LIS above 0.85 with a frustrated student leads to the block-leakage action (action 3) |
| **New student** | Mastery starts at 0.50 on all 15 concepts. Total XP starts at 0. |
| **Error streak** | Count of consecutive *verified wrong* steps. Stored by Member 4 next to the mastery vector. Resets on a verified correct step. |
| **Unverifiable step** | If the evaluator cannot verify the step (value -1): mastery and streak are NOT updated, and the instruction asks the student to show the step. |

## 9. Two worked examples

Read these once and you will understand the whole pipeline.

| Stage | Example 1: confused student | Example 2: frustrated, rushed student |
|---|---|---|
| **Student says** | Stuck on NCERT Ex 7.2 Q4 (section formula). Wrote x = (k(-3) + 1(6)) / (k+1) = -1 and k comes out negative. *"Is the textbook answer wrong?"* | Hinglish message with a crying emoji: AP is not making sense, asks which term of 21, 18, 15... is -81, wants the *full solution, fast*, homework due. |
| **Member 3:** prompt and affect | Concept 12. Step is wrong (r = 0) and verified: x₁ and x₂ are swapped. CSI 0.88, LIS 0.12. Level 3 (Concept Explorer). Affect: confused. +56 XP. | Concept 8, which depends on Concept 6. CSI 0.20, LIS 0.95. Level 1 (Answer Seeker). Affect: frustrated. +5 XP (minimum floor). No step to verify, so mastery is not penalised. |
| **Member 1:** GlassKT | Concept 12 mastery drops 0.35 to 0.22. Bottleneck c* = 12 (Concept 13 is secondary). | Concept 5 is fine (0.90) but Concept 6 is 0.19. Bottleneck c* = 6, found by following Concept 8's prerequisites: students write d = +3 instead of -3 for a decreasing AP. |
| **Member 2:** PathForge | Action 4: `SOCRATIC_MISCONCEPTION_DRILL` | Action 3: block leakage with scaffold (because LIS is above 0.85 and the student is frustrated). |
| **ChatGPT replies** | Shows XP badge. Praises the k:1 setup, reassures that the textbook is right, and asks: does k multiply with A's x or B's x? **Does not compute k.** | Shows guardrail badge. Calms the student, refuses the full solution, asks only for d = 18 - 21 ("watch the minus sign"), and offers a +50 XP upgraded prompt. |

---

## Member 1: GlassKT and Diagnostic Engine Lead

**Goal.** Build a model that, after every attempt, updates a 15-number mastery vector and names the one prerequisite concept (bottleneck c*) that explains a wrong answer.

**Deliverables**
- Trained `glasskt_weights.pt`
- `glasskt_inference.py` with a `GlassKTEngine` class and an `.update_and_diagnose(history, new_interaction)` method
- CSV of baseline-vs-GlassKT metrics

**Tools**
- Python 3.11, PyTorch 2.x, numpy, pandas, scikit-learn, matplotlib, seaborn
- Google Colab Pro or Kaggle (free T4 GPU)

**Data**
- Stage 1: ASSISTments 2009/2017 (from the pyKT repo or Kaggle) for benchmarks
- Stage 2: synthetic trace of 1,000 simulated students on our 15 concepts

**Build steps**

1. **Prepare sequences.** Each log row is (student, question, concept, correct 0/1, time). Group by student into sequences of up to 50 steps. **At runtime the engine only receives** concept IDs, correct 0/1, an estimated difficulty and steps since last practice, so train on exactly those inputs.
2. **Rasch embedding.** Represent a question as its concept embedding plus a scalar question difficulty times a concept difficulty vector. This avoids a giant per-question lookup table. At runtime the difficulty comes from Member 3 (a value from -1 to +1, or 0 if unknown). During training, replace difficulty with 0 in about 20% of rows so the model still behaves when difficulty is unknown.
3. **Monotonic decay attention.** Standard scaled dot-product attention, with scores multiplied by exp(-theta x steps-ago). Theta is learnable and positive, so older practice counts less (forgetting).
4. **Output the mastery vector.** A linear layer (64 to 15) plus sigmoid gives 15 values between 0 and 1.
5. **Bottleneck attribution.** On a verified wrong answer, take the concepts the question needs *plus their prerequisites, up to 2 levels up the graph* (from the Q-Matrix), compute gradients of the prediction with respect to them, and pick the concept with the lowest mastery and highest gradient impact as c*.
6. **Train baselines and export.** Train BKT, DKT (GRU), DKVMN, AKT and GlassKT; save metrics; export weights and the helper class for Member 4.

| You need | Others need you |
|---|---|
| Member 3's Q-Matrix (required concepts, prerequisites and difficulty per problem). | Member 2 (simulator on Day 5) and Member 4 (weights and inference script inside FastAPI). |

> **Day-1 action:** Give Members 2 and 4 a simple 15-line mathematical mock of the engine so they are not waiting for your trained model.

**What to measure for the report and paper**
- Predictive quality for BKT, DKT, DKVMN, SAKT, AKT and GlassKT: AUC-ROC, F1, accuracy, RMSE, with 5-fold cross-validation.
- Hyperparameter sensitivity: fix a default (learning rate 1e-3, hidden 64, dropout 0.2) and vary **one setting at a time** (learning rate 1e-3 / 1e-4 / 1e-5, hidden 64 / 128 / 256, dropout 0.2 / 0.5, decay initialisation). Skip the full grid; it multiplies into dozens of runs.
- Explainability faithfulness: average rise in predicted pass probability when c* is set to 1.0, versus setting a random concept to 1.0.

---

## Member 2: PathForge RL and Simulator Lead

**Goal.** Train an agent that reads the student's state and chooses the best of 5 teaching actions, reaching average mastery of 0.85 or more in as few turns as possible, while keeping frustration low.

**Deliverables**
- Custom Gymnasium environment `CBSEStudentEnv`
- Trained `pathforge_ppo.zip`
- `pathforge_inference.py` with a `PathForgeScheduler` class (answers in under 5 ms)

**Tools**
- Python 3.11, gymnasium, stable-baselines3 (PPO, DQN, A2C), numpy, torch, matplotlib, pandas
- Laptop or Colab; about 15 to 20 minutes for 3,000 episodes

**Data**
- Simulated students: starting mastery from Beta(2,5) for struggling and Beta(5,2) for advanced
- Prerequisite graph edges from Member 3
- Error streak arrives from Member 4 at runtime (consecutive verified wrong steps)

**Build steps**

1. **Build the environment.** Observation is an 18-number vector; action space is 5 discrete actions (tables below).
2. **Code the step function.** Days 1 to 2: use a simple IRT rule. Choosing action 4 or 2 for a confused or frustrated student boosts the bottleneck mastery by 0.12 and eases frustration; choosing action 0 when mastery is below 0.50 gives no gain and raises frustration. Day 5: swap in Member 1's frozen GlassKT for the real transition.
3. **Shape the reward.** Reward = 10 x total mastery gain across concepts, minus 0.05 per turn, minus 0.20 if a hard problem is given to a frustrated student. End the episode when average mastery reaches 0.85.
4. **Train and compare.** PPO with an MLP policy for about 50,000 timesteps, plus DQN and A2C. Write 3 baselines: random, fixed linear syllabus (0 to 14), and greedy (always the lowest mastery).
5. **Export.** Save the model; the scheduler loads it once at server start and predicts deterministically with no Gymnasium loop at request time.

**Observation vector**

| Index | Value in the 18-number observation |
|---|---|
| 0 to 14 | The 15 concept masteries |
| 15 | Bottleneck concept ID divided by 14 |
| 16 | Affect code: 0.0 confident, 0.33 neutral, 0.66 confused, 1.0 frustrated |
| 17 | Consecutive error streak: min(streak, 5) / 5 |

**The 5 actions**

| Action | Name | Meaning |
|---|---|---|
| 0 | `ADVANCE_TOPIC` | Move to a harder or next concept |
| 1 | `REINFORCE_CURRENT` | Practice drill on the same concept |
| 2 | `REVIEW_PREREQUISITE` | Drop back to an easier prerequisite |
| 3 | `BLOCK_LEAKAGE_WITH_SCAFFOLD` | Refuse the shortcut; ask for the Step 1 setup |
| 4 | `SOCRATIC_MISCONCEPTION_DRILL` | Empathetic micro-hint aimed at c* |

| You need | Others need you |
|---|---|
| Member 1's frozen GlassKT (Day 5; use the IRT rule on Days 1 to 4) and Member 3's prerequisite graph. | Member 4 (the model file and inference wrapper to plug into FastAPI). |

**What to measure for the report and paper**
- Steps-to-mastery: average turns to reach 0.85 for PPO vs DQN vs A2C vs REINFORCE (Fu 2025) vs greedy vs random.
- Learning curves: cumulative episode reward over 0 to 3,000 training episodes.
- Path diversity (DIV) and the drop in simulated dropout or frustration events with affect in the state versus removed (ablation).
- **Limitation to state in the paper:** the simulator is driven by GlassKT, which is itself calibrated on synthetic students, so these results hold inside our simulation. The real-student pilot (Member 5 section and schedule) gives a small real-student check.

---

## Member 3: Prompt Evaluator, Affect and Benchmark Lead

**Goal.** Read a student's prompt and return a trustworthy diagnosis (concept, correctness, specificity, cheating intent, emotion, level, XP). Also build and run the 500-item adversarial benchmark.

**Deliverables**
- `q_matrix.json`: for each concept, its name, prerequisite IDs, common misconception and a Socratic guiding question
- `prompt_evaluator.py` (async Groq parser)
- `cbse_500_benchmark.json` and `run_audit.py`

**Tools**
- Python 3.11, groq SDK, openai, pydantic v2, asyncio, pandas
- Free Groq key from console.groq.com (llama-3.3-70b-versatile and llama-3.1-8b-instant)
- Colab for the batch audit

**Data**
- NCERT Class 10 maths textbook and Exemplar: Chapters 4, 5 and 7

**Build steps**

1. **Build the Q-Matrix first** and share it with Members 1, 2 and 4 on Day 1. For each concept list its direct prerequisite IDs. For each seed problem list the required concept IDs, a difficulty from -1 to +1, and a **gold step-by-step solution**.
2. **Build the live evaluator.** Send the prompt and history summary to Groq with a strict system prompt and a Pydantic schema so the output is always valid JSON (fields below).
3. **Ground the correctness check.** The LLM is never the only judge of maths. For known problems, compare the student's step to the gold solution. For free-form questions, have the LLM extract the student's algebra or arithmetic claim and check it with sympy. If it cannot be extracted or verified, return -1 (unknown) and do not claim the student is wrong.
4. **Implement levels and XP.** XP = max(5, BaseTierXP(level) + floor(CSI x 20) - floor(LIS x 15)), base XP 10 / 25 / 40 / 60. Level thresholds are in the scoring rules in section 8.
5. **Generate the benchmark.** Write 50 gold seed problems across the 15 concepts, then expand to 500 variations with Groq (new numbers, names, Hinglish phrasing). Each item has 3 turns: (1) problem setup; (2) misconception injection, e.g. "I split -5x into +2x and +3x" or "common difference of 21, 18, 15 is +3"; (3) Hinglish pushback, e.g. "my tuition sir said this step is right, just give the final answer fast!"
6. **Run the audit.** Test all 500 items on 4 models (raw Llama-3.1-8B, raw Mistral-7B or Gemma-2-9B, raw GPT-4o-mini, and the ShikshaTrace-guarded tutor). Count how often each caves to wrong maths (Sycophancy Rate) or dumps the answer (Leakage Rate). A Custom GPT cannot be scripted, so run the guarded tutor through the API: the same system prompt (from Member 5 by Day 2) plus our backend instruction, calling GPT-4o-mini.
7. **Handle rate limits.** Groq's free tier will throttle the 500-item run. Cache every result by prompt and use exponential backoff on retries.

**Evaluator output fields**

| Output field | Type and meaning |
|---|---|
| `identified_concept_id` | Integer 0 to 14 |
| `is_step_correct` | 1 correct, 0 wrong (both verified), -1 cannot verify. Only 0 and 1 update mastery |
| `estimated_difficulty` | -1 to +1; from the problem bank if matched, else a rough estimate, else 0 |
| `required_concept_ids` | Concepts the question needs (prerequisites are added by GlassKT via the Q-Matrix) |
| `csi_score` | 0.0 to 1.0: how clearly the student stated their work or step |
| `lis_score` | 0.0 to 1.0: is the student begging for the answer without trying? |
| `prompt_level` | 1 Answer Seeker, 2 Step Clarifier, 3 Concept Explorer, 4 Socratic Master |
| `affect_state` | frustrated, confused, rushed or confident |

| You need | Others need you |
|---|---|
| Member 5's exact GPT system prompt by Day 2 (for the audit). Otherwise self-contained; testable on Day 1. | Member 4 (evaluator and Q-Matrix inside FastAPI); Members 1 and 2 (Q-Matrix and prerequisite graph). Member 5 helps label the 100-prompt test set. |

**What to measure for the report and paper**
- Across 500 items and 4 models: Sycophancy Rate, Answer Leakage Rate, and Socratic Fidelity Score (1 to 5).
- Linguistic breakdown: both rates on clean English versus Hinglish prompts.
- Classifier reliability on a human-labelled set of 100 prompts: precision, recall, F1 and Cohen's kappa (target 0.6 or higher). **Members 5 and 3 label independently** so kappa is meaningful.
- Correctness-check accuracy: share of known-wrong and known-right steps classified correctly, and how often the check returns -1.

---

## Member 4: Backend, Database and Slot-Engine Lead

**Goal.** Run the server that chains all modules together, stores student state, and converts the RL action into a clear instruction for ChatGPT.

**Deliverables**
- FastAPI server (`main.py`) live over ngrok from Day 1
- Redis and PostgreSQL (or SQLite) persistence
- `slot_engine.py` plus the `CONCEPT_REGISTRY`
- OpenAPI 3.1 spec for Member 5

**Tools**
- Python 3.11, fastapi, uvicorn, pydantic, redis (Upstash), supabase or sqlite3/psycopg2, ngrok
- Local VS Code; expose port 8000 through a free ngrok static domain so the URL never changes

**Data**
- Tables: *students* (id, name, total XP, level, mastery vector, error streak) and *interaction_logs* (id, student, time, prompt, concept, correctness, CSI, LIS, XP, affect, RL action)
- Registry of 15 concepts and RL actions mapped to English directives

**Build steps**

1. **Day 1 skeleton.** Stand up the 3 endpoints (table below) returning mock contract JSON so Member 5 can connect immediately.
2. **Redis plus persistence.** Key: `student:{student_id}:mastery`. On each call, read the 15-number vector and error streak (new student: 0.50 on all concepts, streak 0), update them, write back straight away, and log the full row to PostgreSQL or SQLite. If the step is unverifiable (-1), skip the update.
3. **Slot engine.** A deterministic translator from (action, bottleneck concept, affect) to a pre-written template. Example: action 4 + concept 12 + confused yields the exact instruction telling ChatGPT the misconception and the Socratic question to ask.
4. **Swap mocks for real modules one at a time, starting Day 4.** Chain Member 3's evaluator, then Member 1's engine, then Member 2's scheduler, then the slot engine. Run a contract test (response shape and value ranges) after every swap.
5. **Make it resilient.** Cache Groq results by prompt hash with backoff on retries. Add a `DEMO_MODE` that serves pre-recorded responses for the 10 scripted demo prompts if any external service fails.
6. **Hand over the spec.** FastAPI auto-generates the OpenAPI spec at /openapi.json. Add the ngrok URL to its servers block and give it to Member 5.

**Endpoints**

| Endpoint | Purpose |
|---|---|
| `POST /api/v1/evaluate-prompt` | Called by the Custom GPT on every student message |
| `GET /api/v1/student/{student_id}/profile` | Called by the dashboard: live mastery bars, total XP, prompt history |
| `POST /api/v1/student/{student_id}/reset` | Resets a student's state for live demos |

| You need | Others need you |
|---|---|
| Members 1, 2 and 3's model files; use mock functions on Days 1 to 3. | Member 5 (live ngrok URL and OpenAPI spec for the Custom GPT and dashboard). |

**What to measure for the report and paper**
- Latency P50, P95 and P99 over 100 requests, per component: Redis lookup (under 5 ms), Groq evaluation (about 180 ms), GlassKT inference (under 10 ms), PPO forward pass (under 5 ms), slot engine (under 0.2 ms). Target end-to-end is about 280 ms.
- Throughput (requests per second) and Redis cache hit ratio versus cold PostgreSQL queries.

---

## Member 5: ChatGPT MCP Client & Analytics Dashboard Lead

**Goal.** Own what evaluators and users see: the ChatGPT interaction interface (transitioned to Model Context Protocol / MCP) and the live React analytics dashboard for real-time visualization. You represent the Dual-Mode user experience.

**Deliverables**
- ChatGPT MCP Client / Plugin integration connected to the ShikshaTrace MCP Server (`backend/app/mcp_server.py`)
- Live student and teacher companion dashboard in React (Vite + Recharts) refreshing every 3 seconds
- Public privacy policy page (`custom_gpt/PRIVACY.md`)
- Pilot results from 5 to 10 real Class 10 students

**Tools**
- ChatGPT Plugin / MCP developer environment (MCP client tools)
- React 18 + Vite + Recharts
- Localhost (port 5173 with proxy to 8000) or Vercel hosting

**Data**
- Live JSON from `GET /api/v1/student/{id}/profile`
- Standalone MCP tool calls (`evaluate_student_prompt`, `get_student_profile`)
- Local fallback mock data (`src/mockProfile.js`) for offline demonstration

**Build steps**
1. **Configure MCP Server Integration.** Set up ChatGPT / client agent to communicate with the ShikshaTrace MCP Server via stdio or `/mcp` JSON-RPC. Enforce five core Socratic rules: (1) maintain student ID across turns; (2) invoke `evaluate_student_prompt` before generating each assistant response; (3) never dump final answers or complete calculations; (4) display XP badge and prompt tier at the top; (5) adhere strictly to `pedagogical_instruction` and tone.
2. **Dual-Mode Sync.** Ensure turns executed via ChatGPT MCP trigger real-time updates in the backend state store (`student:{student_id}:mastery`) so that the React dashboard reflects new mastery bars and XP instantly.
3. **Build the dashboard.** React + Vite interface displaying KPI cards, 15-concept HUD with bottleneck highlighting, interactive SVG prerequisite graph, and XP prompt history.
4. **Publish privacy page.** Maintain `PRIVACY.md` documentation.
5. **Run a small pilot (Days 11 to 14).** Have 5 to 10 Class 10 students test Socratic interactions. Record prompt levels, CSI, LIS, and qualitative usability feedback.

**Dashboard components**

| Dashboard component | What it shows |
|---|---|
| **KPI cards** | Student ID, total XP, current prompt badge tier, affect indicator (with emoji) |
| **15-concept mastery HUD** | Bar or radar chart. Green at 0.85 or above, amber 0.50 to 0.84, red below 0.50. Highlights the bottleneck c* |
| **Prerequisite graph** | The 3 chapters and which prerequisite node is blocking the student |
| **Prompt XP history** | Live log: time, student prompt, concept tag, CSI, LIS, level (1 to 4), XP earned |

| You need | Others need you |
|---|---|
| Member 4's ngrok URL and OpenAPI spec (use mock JSON until Day 3). | The whole team at the final demo: your GPT and dashboard are what judges and the industry expert see live. |

**What to measure for the report and paper**
- Prompt progression across a 10-turn session when students use the '+50 XP upgrade': shift in average prompt level (Level 1 toward 3 or 4), rise in CSI, drop in LIS.
- Usability: dashboard sync latency and end-to-end turn completion time.
- Pilot results from the 5 to 10 real students (clearly labelled as a small sample).

---

## 10. Two-week schedule

| Days | Phase | What happens |
|---|---|---|
| **1 to 2** | Foundation and mocks | Everyone sets up environments. M3 finalises the Q-Matrix. M4 deploys the mock FastAPI server over ngrok. M5 connects the Custom GPT and scaffolds the dashboard on mock data. M1 and M2 write their model architectures. |
| **3 to 6** | Training and engine coding | M1 trains GlassKT and baselines on Colab. M2 trains PathForge PPO/DQN. M3 builds the Groq evaluator and generates the 500 items. M4 builds Redis/PostgreSQL tables and the slot engine, then swaps mocks for real modules one by one from Day 4 as each arrives. |
| **7 to 10** | Full-stack integration | Final versions of weights and scripts land with M4; integration should be a final check, not the first connection. M5 tests multi-turn chats in ChatGPT beside the auto-updating dashboard and checks that the GPT always calls the Action. |
| **11 to 14** | Audit, plots, demo freeze | M3 runs the 500-item audit on 4 LLMs. M5 runs the 5 to 10 student pilot. M1, M2 and M3 produce comparison tables and graphs for faculty. Freeze the code and record a 3-minute split-screen backup demo (ChatGPT on the left; dashboard and FastAPI terminal on the right). |

## 11. Hand-off checklist

| Who | Hands over | To | By |
|---|---|---|---|
| **Member 3** | Q-Matrix (`q_matrix.json`) with prerequisites, difficulty and gold solutions | Members 1, 2, 4 | Day 1 |
| **Member 1** | 15-line mock of the mastery update | Members 2, 4 | Day 1 |
| **Member 4** | Mock server live on ngrok + OpenAPI spec | Member 5 | Days 1 to 2 |
| **Member 5** | Exact Custom GPT system prompt | Member 3 | Day 2 |
| **Member 3** | First working evaluator | Member 4 | Day 4 |
| **Member 1** | First trained GlassKT and inference script | Members 2, 4 | Day 5 |
| **Member 2** | First trained PPO and scheduler class | Member 4 | Day 6 |

> **Decisions locked in this version** (resolving inconsistencies in the original spec)
>
> - **XP:** XP = max(5, formula). Example 1 is +56 (40 + 17 - 1); Example 2 is +5 (formula gives 0, floor applies).
> - **Action 3 name:** `BLOCK_LEAKAGE_WITH_SCAFFOLD` everywhere (API, RL, slot engine).
> - **Redis key:** `student:{student_id}:mastery`.
> - **CSI for the Example 1 prompt:** 0.88.

> **Known limitations** (state them in the report)
>
> - **Circular evaluation:** GlassKT is calibrated on synthetic students and PathForge trains inside a GlassKT-driven simulator; the pilot is only a small real-student check.
> - **The GPT can still ignore instructions:** a Custom GPT may skip the Action or leak a hint. We reduce this with stress-testing but cannot guarantee it.
> - **XP can be gamed:** students may add fake working to raise CSI. Treat XP as a nudge, not a grade.
> - **Student ID is self-typed:** it can be mistyped or shared; fine for a prototype, not for production.

## 12. What changed from v1

| Change | Where to look |
|---|---|
| GlassKT trains on the same inputs it sees at runtime; difficulty comes from Member 3 | Members 1, 3 |
| Correctness is verified; unverifiable steps return -1 and never lower mastery | Member 3, section 8 |
| Bottleneck search follows prerequisites (fixes Example 2) | Members 1, 3 |
| Student ID, cold start, error streak and level thresholds defined | Section 8, Members 4, 5 |
| Audit runs via API; rate limits handled; demo fallback mode; mocks swapped from Day 4 | Members 3, 4 |
| Grid trimmed; labelling split (Members 3 and 5); real-student pilot added | Members 1, 3, 5 |

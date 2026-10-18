# Member 2: PathForge RL and Simulator

**Folder:** `ml/pathforge/`. Spec: handbook section "Member 2".

## Deliverables
- Gymnasium environment `CBSEStudentEnv` (`env.py`).
- Trained `pathforge_ppo.zip` and `inference.py` with a `PathForgeScheduler` class (under 5 ms).
- Steps-to-mastery comparison: PPO vs DQN vs A2C vs REINFORCE vs greedy vs random; learning curves; affect ablation.

## Interface to implement
`shared.interfaces.Scheduler`:
```python
choose_action(mastery, bottleneck_id, affect_state, error_streak) -> RLAction
```
Observation (18 floats): 15 masteries, bottleneck/14, affect code (0.0 confident, 0.33 neutral, 0.66 confused, 1.0 frustrated), min(streak,5)/5.
Actions: `ADVANCE_TOPIC`, `REINFORCE_CURRENT`, `REVIEW_PREREQUISITE`, `BLOCK_LEAKAGE_WITH_SCAFFOLD`, `SOCRATIC_MISCONCEPTION_DRILL`.

## Mock to replace
`ml/pathforge/mock.py` (`MockScheduler`). Real class goes in `inference.py`; set `USE_REAL_PATHFORGE=true` to test it in the backend.
The leakage guardrail stays in `backend/app/pipeline.py`.

## Dependencies
- Needs Member 1's frozen GlassKT (Day 5; use a simple IRT rule on Days 1-4) and Member 3's prerequisite graph (`data/q_matrix.json`).
- Needed by Member 4 (model file and wrapper).

## Checklist
- [ ] **Days 1-2:** write `CBSEStudentEnv` with the simple IRT step rule; reward shaping (10 x mastery gain - 0.05/turn - 0.20 hard problem to frustrated student).
- [ ] **Days 3-4:** simulated students (Beta(2,5) struggling, Beta(5,2) advanced); write random, linear syllabus and greedy baselines.
- [ ] **Day 5:** swap in GlassKT for the transition.
- [ ] **Day 6:** first trained PPO and `PathForgeScheduler` to Member 4.
- [ ] **Days 7-10:** train PPO (~50k steps) plus DQN and A2C; final model to Member 4; contract tests pass with the real scheduler.
- [ ] **Days 11-14:** learning curves, DIV metric, affect ablation; state the circular-evaluation limitation.

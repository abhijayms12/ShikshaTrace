# AGENTS.md: ml/pathforge (Member 2)

**Interface:** `shared.interfaces.Scheduler`:
`choose_action(mastery, bottleneck_id, affect_state, error_streak) -> RLAction`.

**Files you own:** everything in `ml/pathforge/` (`env.py`, `train.py`, `inference.py`, `mock.py`, `tests/`).
Entry point for the backend: `inference.PathForgeScheduler`.

**Rules:** Observation is 18 floats (15 masteries, bottleneck/14, affect code, min(streak,5)/5). Use the 5 actions in `shared/constants.py`.
The leakage guardrail is applied by the backend pipeline. Do not edit `shared/`. Never run `git commit` or `git push`; suggest a one-line commit message instead.

**Definition of done:** `PathForgeScheduler` passes `ml/pathforge/tests/` and `pytest`; the backend works with `USE_REAL_PATHFORGE=true`;
`pathforge_ppo.zip` is delivered; inference under 5 ms; PPO vs DQN vs A2C vs baselines results saved.

# PathForge Team Handoff

## Completed

- `env.py` implements `CBSEStudentEnv` with Gymnasium observation and action
  spaces: 18 observation values (15 masteries, normalized bottleneck ID, affect,
  normalized error streak) and five discrete teaching actions.
- Seeded `reset()` samples struggling and advanced students using Beta(2, 5) and
  Beta(5, 2) mastery profiles and initializes bottleneck, affect, and streak.
- The IRT-style `step()` increases bottleneck mastery by 0.12 for prerequisite
  review or misconception drill when confused/frustrated; advancing below 0.50
  mastery raises frustration without a mastery gain.
- Reward and episode termination follow the handbook: `10 * mastery gain - 0.05`
  per turn, minus 0.20 for advancing while frustrated; terminate at 0.85 average
  mastery.
- The deterministic `MockScheduler` remains available for backend use.
- Verification completed: `python -m pytest ml/pathforge/tests/test_pathforge_mock.py -q`
  passed (11 tests), and Gymnasium's `check_env` passed.

## Known limitations / decisions for the team

- This is the initial IRT-style simulator, not a GlassKT-driven transition.
- `_error_streak` is initialized to zero and never changes during an episode.
- `step()` never returns `truncated=True`; add an episode limit if needed for
  stable training.
- The bottleneck is sampled independently of mastery; confirm that this matches
  the intended training scenario.

## Remaining deliverables

1. Agree on the simulator assumptions above, then refine and test transitions.
   The handbook specifies swapping in GlassKT for the transition after the IRT
   baseline is established.
2. Implement `train.py`: train PPO (about 50,000 timesteps), plus DQN and A2C;
   implement random, linear-syllabus, and greedy baselines. The member handoff
   also requests REINFORCE comparisons.
3. Save `pathforge_ppo.zip`; report steps-to-mastery and learning curves.
4. Implement `PathForgeScheduler` in `inference.py`: load the policy once,
   encode the runtime state into the 18-value observation, return an `RLAction`,
   and measure the under-5-ms inference target.
5. Test the real scheduler and backend with `USE_REAL_PATHFORGE=true`; run the
   relevant repository tests.
6. Measure path diversity and affect ablation, and document the circular
   evaluation limitation (training and evaluation depend on the simulator).

## References

- Full checklist: `docs/members/member-2.md`
- Environment and evaluation specification: PathForge section in
  `docs/handbook.md`
- Scheduler contract: `shared.interfaces.Scheduler`

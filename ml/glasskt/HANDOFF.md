# GlassKT handoff (Members 2 and 4)

Package: `ml/glasskt/`. The frozen rules are in [CLAUDE.md](CLAUDE.md) and win
over any other doc.

## Install

```bash
pip install -e ./ml/glasskt
```

## What exists today

`GlassKTEngine` (trained, fold-0 weights in `artifacts/`) and `MockGlassKTEngine`
(rule-based) share one API, so they are interchangeable. The backend loads the
real one with `USE_REAL_GLASSKT=true` (`from ml.glasskt.inference import GlassKTEngine`).
Inference is about 0.4 ms per call (`make bench`). `glasskt.synth.SimStudent` is
a steppable simulated student (see "Member 2" below).

## Example call

```python
from glasskt import GlassKTEngine       # or MockGlassKTEngine, same API

engine = GlassKTEngine()                # weights_path=None, q_matrix_path=None, device="cpu"

history = []                            # Member 4: load from Redis key student:{id}:history
new_interaction = {
    "concept_id": 8,                    # AP_FIND_N
    "required_concept_ids": [8, 7],
    "correct": 0,                       # 1 right, 0 wrong, -1 unverifiable
    "difficulty": 0.0,                  # [-1, 1], 0 means unknown
    # "steps_since_last": 1,           # optional; derived from the history when absent
}

out = engine.update_and_diagnose(history, new_interaction)

out["mastery_vector"]         # 15 floats in 0..1, 4 dp
out["bottleneck_concept_id"]  # int, always concept_id, a required concept, or a prerequisite of those
out["bottleneck_source"]      # "attribution" | "lowest_mastery" | "cold_start"
out["bottleneck_scores"]      # {"8": 0.0, "7": -0.0555, "5": -0.0092, "6": -0.0231}: m_asked - m_c, string keys
out["history"]                # last 50 verified interactions
```

## Member 4: storage

After every call, write both values back:

| Redis key | Value |
|---|---|
| `student:{id}:history` | `out["history"]` (JSON list of interaction dicts) |
| `student:{id}:mastery` | `out["mastery_vector"]` |

Pass the stored history back in on the next call. The whole output survives
`json.loads(json.dumps(out)) == out`; `bottleneck_scores` keys are strings for
that reason.

New additive field `out["concept_evidence"]`: 15 ints, the verified attempts per concept in
`out["history"]` (each required concept of a step is one attempt). It is derived from the history, so
there is nothing new to store; pass it through to the API response if the dashboard needs it. The
backend and the `shared/` schemas ignore unknown keys today, and `shared/interfaces.py` still lists the
old keys in its docstring (a doc-only gap for the team to update; the contract is `CLAUDE.md`).

## Members 4 and 5: showing mastery honestly

A concept with fewer than 2 verified attempts is barely observed: its mastery number is close to a guess.
**The dashboard (Member 5) should grey out every concept with `concept_evidence[c] < 2`** (or show it as
"not enough data yet") and not rank or highlight it. Member 4: expose `concept_evidence` next to
`mastery_vector` in the student profile response so the dashboard can do this. On synthetic data the
model's mastery for a concept is worse than a student-level average at 0, 1 and 2 attempts, and at 3 or
more it only wins on the three heavily practised chapter-opening concepts (0, 5, 10), not elsewhere
(see `results/mastery_calibration_fold0.md`). Per-concept numbers are weak evidence at any level.

The bottleneck on a wrong answer is the asked concept unless a prerequisite has at least
`min_attempts` attempts and is weaker by more than `delta` (settings in `artifacts/config.json`,
`attribution`). With the shipped settings prerequisite blame is rare (about 6% of the wrong answers
that truly have a prerequisite cause), and about 65% of the time it does point at a real prerequisite
cause, but it names the exact one only about 2% of the time on synthetic data; read a non-asked
bottleneck as a hint.

Rules that matter for storage:

- No verified answers yet (`n_verified == 0`): mastery is all 0.50, source is
  `"cold_start"`, bottleneck is `concept_id`.
- The first verified answer counts immediately: mastery is blended
  `0.5 * (1 - w) + model * w` with `w = min(1, n_verified / 5)`, so it moves off
  0.50 right away and is fully model-driven from the fifth answer.
- `correct == -1` returns the same mastery and history as a recompute on the
  stored history. Do not update the error streak either.
- `steps_since_last` is optional. Leave it out and the engine derives it from
  the stored history (steps since that concept last appeared, 0 if never seen).
  The `Interaction` schema in `shared/schemas.py` needs no change.

## Member 2: environment sketch

Use `mastery_vector` as the 15-dim mastery part of the PathForge state and
`bottleneck_concept_id` as the concept to target. The mock returns
`"lowest_mastery"` as the source even after wrong answers; the real engine
returns `"attribution"` there.

`CBSEStudentEnv` has two sides:

| Side | Class | Used for |
|---|---|---|
| Truth | `glasskt.synth.SimStudent(seed, group=None)` | answers each item (`step(...)` returns 1 or 0), holds the hidden mastery |
| Observation | `GlassKTEngine` | turns the answers into what the tutor can see |

Observation (18 floats, `docs/handbook.md`): the engine's 15-float `mastery_vector`,
`bottleneck_concept_id / 14`, the affect code (0.0 confident, 0.33 neutral, 0.66 confused,
1.0 frustrated) and `min(streak, 5) / 5`. Affect and the error streak are yours: the affect
rule is Member 2's (handbook, build step 2), and `affect_rule` below is a placeholder. Use
`student.true_mastery()` for the reward and for evaluation only, never in the observation.
`SimStudent` has no curriculum, so the policy's action has to be turned into a concept.
`student.reset(seed=...)` starts a new episode; the same seed replays the same student.

```python
import numpy as np
from glasskt import GlassKTEngine
from glasskt.synth import SimStudent

AFFECT = {"confident": 0.0, "neutral": 0.33, "confused": 0.66, "frustrated": 1.0}
def affect_rule(affect, correct, streak):         # placeholder: replace with M2's rule (handbook, build step 2)
    return "confident" if correct else ("frustrated" if streak >= 3 else "confused")

engine, student = GlassKTEngine(), SimStudent(seed=0)   # observation side = engine, truth = student
history, streak, affect = [], 0, "neutral"
for turn in range(40):
    before = sum(student.true_mastery())
    concept = int(np.argmin(student.effective_mastery()))      # stand-in for the policy's choice
    correct = student.step(concept, [concept], 0.0)            # truth answers: 1 or 0
    streak = 0 if correct else streak + 1
    affect = affect_rule(affect, correct, streak)
    out = engine.update_and_diagnose(history, {"concept_id": concept, "required_concept_ids": [concept],
                                               "correct": correct, "difficulty": 0.0})
    history = out["history"]                                   # pass it back next turn
    obs = np.array(out["mastery_vector"] + [out["bottleneck_concept_id"] / 14, AFFECT[affect], min(streak, 5) / 5],
                   dtype=np.float32)                           # 18 floats, as the handbook says
    reward = 10 * (sum(student.true_mastery()) - before) - 0.05   # true mastery: reward only, never in obs
```

Things to know before you train on it:

- The engine has seen only the simulator's students (fold 0 of 1,000 synthetic students), so
  results hold inside the simulation, as the handbook's limitation says.
- On a wrong answer the bottleneck is the asked concept unless a prerequisite candidate is weaker
  by more than `delta` (the margin rule, CLAUDE.md "Engine and simulator"). Scores are
  `m_asked - m_c`: above 0 means that candidate is weaker than the asked concept. The rule picks a
  non-asked bottleneck on a minority of wrong answers, and which prerequisite it names is right only
  about 28% of the time (a random candidate: about 34%), so treat `bottleneck_concept_id` as a hint
  and expect most wrong answers to blame the asked concept.
- Call `engine.update_and_diagnose` once per turn (about 0.4 ms), passing the history back.

## Q-Matrix

The engine reads the Q-Matrix from the constructor argument, else the env var
`SHIKSHA_QMATRIX`, else Member 3's repo-root `data/q_matrix.json`. The weights are
tied to the Q-Matrix they were trained on (see CLAUDE.md, "Q-Matrix").

## Shared protocol change (needs Member 4 review)

`shared/interfaces.py` `MasteryEngine` now declares
`update_and_diagnose(history: list[dict], new_interaction: dict) -> dict`. That
is a separate commit in this PR. The backend still uses the old signature and is
not edited here; a PR comment lists what Member 4 must change.

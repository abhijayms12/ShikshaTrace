# PathForge

PathForge provides an affect-aware Gymnasium student simulator, SB3 training
entry point, and a scheduler implementing `shared.interfaces.Scheduler`.

## Setup, training, and verification

Use standard 64-bit Python 3.11 on Windows; the MSYS Python build is not
compatible with the NumPy and PyTorch wheels used by Stable-Baselines3. From
the repository root, create an isolated environment and install backend, RL,
and GlassKT dependencies:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r ml/pathforge/requirements.txt
python -m pip install -e ml/glasskt
```

Train PPO, DQN, A2C and REINFORCE (50,000 timesteps each by default), then run
the focused PathForge tests and the repository suite:

```powershell
python -m ml.pathforge.train
pytest ml/pathforge/tests
pytest
```

After training, verify `USE_REAL_PATHFORGE` through the backend pipeline. This
uses the mock evaluator and GlassKT so no API keys or external services are
needed:

```powershell
python -m ml.pathforge.verify_integration
```

The integration check fails if the backend selected the mock scheduler, if a
PathForge action falls outside the shared action enum, or if the pipeline does
not return a mastery vector and pedagogical instruction.

The default comparison evaluates PPO, DQN, A2C and REINFORCE alongside random,
linear-syllabus, greedy-lowest-mastery and a separately trained affect-blind
PPO on the same 50 simulation seeds. It writes `pathforge_comparison.csv`
and `pathforge_learning_curves.csv` with steps, return, final mastery,
frustration turns and action diversity. To train only PPO and generate its
learning curve without the slower comparison agents, run:

```powershell
python -m ml.pathforge.train --no-compare
```

These are simulator results, not evidence of outcomes for real students.

Training writes `pathforge_ppo.zip` in this directory. The generated model and
results are local artifacts and are not checked into Git by default. Keep
`USE_REAL_PATHFORGE=false` until training has produced the model.

## Simulator and inference details

The environment samples student mastery from a struggling/advanced Beta
mixture, reads prerequisite edges from `data/q_matrix.json`, and simulates
verified outcomes with an IRT-like response model. The optional GlassKT hook
has signature
`(mastery_vector, concept_id, is_step_correct, difficulty) -> mastery_vector`.
No live GlassKT adapter is wired by default because GlassKT is sequential and
the simulator outcomes remain simulated.

Backend inference loads PPO weights once:

```python
from ml.pathforge.inference import PathForgeScheduler
scheduler = PathForgeScheduler("ml/pathforge/pathforge_ppo.zip")
```

The policy uses the frozen Scheduler contract, builds the 18-value observation
and maps predictions to the shared `RLAction` enum.

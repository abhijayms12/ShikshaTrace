"""Legacy adapter: keeps `ml.glasskt.mock.MockMasteryEngine` importable.

backend/app/pipeline.py still calls the old `(mastery, interaction) -> (mastery, bottleneck)`
signature. This wraps the new engine's rules (ml/glasskt/CLAUDE.md wins) behind that
signature until Member 4 migrates to `glasskt.MockGlassKTEngine`. Delete it then.
"""
import sys
from pathlib import Path

try:
    import glasskt  # noqa: F401
except ImportError:  # not pip-installed: use the sibling src/ so the root pytest keeps working
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from glasskt.mock_engine import MockGlassKTEngine, apply_step


class MockMasteryEngine:
    def __init__(self):
        self._engine = MockGlassKTEngine()

    def update_and_diagnose(self, mastery, interaction):
        """Returns (new_mastery, bottleneck_concept_id). `interaction` is duck-typed."""
        step = {
            "concept_id": interaction.concept_id,
            "required_concept_ids": list(interaction.required_concept_ids),
            "correct": interaction.is_step_correct,
        }
        new = list(mastery)
        apply_step(new, step)  # -1 leaves mastery unchanged
        candidates = self._engine.candidates(step)
        return new, min(candidates, key=lambda c: new[c])

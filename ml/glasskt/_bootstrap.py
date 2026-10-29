"""Make `import glasskt` work when the package is not pip-installed.

The backend and the root pytest import `ml.glasskt.*` without installing
ml/glasskt, so fall back to the sibling src/ folder. Import this module first.
"""
import sys
from pathlib import Path

try:
    import glasskt  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

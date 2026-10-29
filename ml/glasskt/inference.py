"""Entry point for the backend: `from ml.glasskt.inference import GlassKTEngine`.

The engine lives in src/glasskt/inference.py (import `glasskt.inference`); this re-exports it
so the backend's USE_REAL_GLASSKT=true path works without pip-installing the package.
"""
from . import _bootstrap  # noqa: F401  (must run before the glasskt import)
from glasskt.inference import GlassKTEngine

__all__ = ["GlassKTEngine"]

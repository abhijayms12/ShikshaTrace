"""GlassKT knowledge-tracing engine for ShikshaTrace."""
from .mock_engine import MockGlassKTEngine
from .qmatrix import QMatrix, QMatrixError, load_qmatrix

__all__ = ["GlassKTEngine", "MockGlassKTEngine", "QMatrix", "QMatrixError", "load_qmatrix"]


def __getattr__(name: str):
    # GlassKTEngine needs torch; import it only when asked, so the mock path (backend, tests) stays light.
    if name == "GlassKTEngine":
        from .inference import GlassKTEngine

        return GlassKTEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

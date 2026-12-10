"""Exercise real PathForge through the backend pipeline after training.

Run at the repository root after generating pathforge_ppo.zip:
``python -m ml.pathforge.verify_integration``.
"""
from __future__ import annotations

from time import perf_counter

from backend.app.config import Settings
from backend.app.pipeline import OrchestrationPipeline
from shared.constants import AffectState, RLAction
from shared.schemas import EvaluateRequest


def main() -> None:
    settings = Settings(
        USE_REAL_EVALUATOR=False,
        USE_REAL_GLASSKT=False,
        USE_REAL_PATHFORGE=True,
        DEMO_MODE=False,
    )
    pipeline = OrchestrationPipeline(settings)
    assert pipeline.scheduler.__class__.__name__ == "PathForgeScheduler", (
        f"backend selected {pipeline.scheduler.__class__.__name__}, expected PathForgeScheduler"
    )

    started = perf_counter()
    action = pipeline.scheduler.choose_action(
        [0.5] * 15, 0, AffectState.CONFUSED, 1
    )
    inference_ms = (perf_counter() - started) * 1000.0
    assert action in set(RLAction)

    response = pipeline.evaluate(EvaluateRequest(
        student_id="pathforge_integration",
        current_prompt="I tried factoring x^2 + 5x + 6; can you check my first step?",
    ))
    assert response.rl_action_type in set(RLAction)
    assert len(response.updated_mastery_vector) == 15
    assert response.pedagogical_instruction

    print(f"backend scheduler: {pipeline.scheduler.__class__.__name__}")
    print(f"scheduler action: {action.value}; inference: {inference_ms:.3f} ms")
    print(f"pipeline action: {response.rl_action_type.value}")
    print("backend PathForge integration: passed")


if __name__ == "__main__":
    main()

"""Deterministic mock scheduler (Day-1 stand-in for Member 2's PPO agent).

TODO(member-2): replace with inference.PathForgeScheduler (same interface).
The leakage guardrail (LIS > 0.85 and frustrated) is applied in backend/app/pipeline.py.
"""
from shared.constants import AffectState, RLAction

ADVANCE_MASTERY = 0.70
LOW_MASTERY = 0.50


class MockScheduler:
    def choose_action(
        self,
        mastery: list[float],
        bottleneck_id: int,
        affect_state: AffectState,
        error_streak: int,
    ) -> RLAction:
        upset = affect_state in (AffectState.CONFUSED, AffectState.FRUSTRATED)
        if error_streak >= 3:
            return RLAction.REVIEW_PREREQUISITE
        if error_streak >= 1 and upset:
            return RLAction.SOCRATIC_MISCONCEPTION_DRILL
        if affect_state == AffectState.RUSHED:
            return RLAction.BLOCK_LEAKAGE_WITH_SCAFFOLD
        if mastery[bottleneck_id] >= ADVANCE_MASTERY and affect_state == AffectState.CONFIDENT:
            return RLAction.ADVANCE_TOPIC
        if mastery[bottleneck_id] < LOW_MASTERY and upset:
            return RLAction.SOCRATIC_MISCONCEPTION_DRILL
        return RLAction.REINFORCE_CURRENT

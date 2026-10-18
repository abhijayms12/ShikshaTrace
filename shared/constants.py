"""Frozen constants and scoring rules (handbook sections 8 and 9)."""
import math
from enum import Enum

NUM_CONCEPTS = 15

# Cold start for a new student
COLD_START_MASTERY = 0.50
COLD_START_XP = 0
COLD_START_ERROR_STREAK = 0

# XP = max(MIN_XP, BASE_TIER_XP[level] + floor(CSI * 20) - floor(LIS * 15))
BASE_TIER_XP = {1: 10, 2: 25, 3: 40, 4: 60}
MIN_XP = 5

# Guardrail: LIS above this AND a frustrated student -> BLOCK_LEAKAGE_WITH_SCAFFOLD
LEAKAGE_GUARDRAIL_LIS = 0.85

# Redis key holding the 15-number mastery vector
REDIS_MASTERY_KEY = "student:{student_id}:mastery"

_EPS = 1e-9  # protects floor() from float noise such as 0.35 * 20


class AffectState(str, Enum):
    FRUSTRATED = "frustrated"
    CONFUSED = "confused"
    RUSHED = "rushed"
    CONFIDENT = "confident"


class RLAction(str, Enum):
    """The 5 teaching moves. Order = action id 0..4."""
    ADVANCE_TOPIC = "ADVANCE_TOPIC"
    REINFORCE_CURRENT = "REINFORCE_CURRENT"
    REVIEW_PREREQUISITE = "REVIEW_PREREQUISITE"
    BLOCK_LEAKAGE_WITH_SCAFFOLD = "BLOCK_LEAKAGE_WITH_SCAFFOLD"
    SOCRATIC_MISCONCEPTION_DRILL = "SOCRATIC_MISCONCEPTION_DRILL"


RL_ACTION_IDS = {action: i for i, action in enumerate(RLAction)}


def mastery_key(student_id: str) -> str:
    return REDIS_MASTERY_KEY.format(student_id=student_id)


def compute_level(csi: float, lis: float, states_hypothesis: bool = False) -> int:
    """Prompt level 1-4 from CSI and LIS."""
    if lis >= 0.60 or csi < 0.30:
        return 1
    if csi >= 0.90 and lis <= 0.10 and states_hypothesis:
        return 4
    if csi > 0.70 and lis < 0.30:
        return 3
    return 2


def compute_xp(level: int, csi: float, lis: float) -> int:
    """XP = max(5, BaseTierXP(level) + floor(CSI*20) - floor(LIS*15))."""
    raw = BASE_TIER_XP[level] + math.floor(csi * 20 + _EPS) - math.floor(lis * 15 + _EPS)
    return max(MIN_XP, raw)

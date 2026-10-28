"""Pydantic v2 models for the API contract and the evaluator output."""
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from shared.constants import (
    COLD_START_ERROR_STREAK,
    COLD_START_MASTERY,
    COLD_START_XP,
    NUM_CONCEPTS,
    AffectState,
    RLAction,
)

ConceptId = Annotated[int, Field(ge=0, le=NUM_CONCEPTS - 1)]
Unit = Annotated[float, Field(ge=0.0, le=1.0)]
MasteryVector = Annotated[list[Unit], Field(min_length=NUM_CONCEPTS, max_length=NUM_CONCEPTS)]


class EvaluateRequest(BaseModel):
    student_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")
    current_prompt: str = Field(min_length=1, max_length=4000)
    chat_history_summary: str = Field(default="", max_length=2000)


class EvaluatorOutput(BaseModel):
    """What Member 3's evaluator returns for one prompt."""
    identified_concept_id: ConceptId
    required_concept_ids: list[ConceptId]
    is_step_correct: Literal[1, 0, -1]  # 1 correct, 0 wrong, -1 cannot verify
    estimated_difficulty: float = Field(default=0.0, ge=-1.0, le=1.0)
    csi_score: Unit
    lis_score: Unit
    prompt_level: int = Field(ge=1, le=4)
    affect_state: AffectState


class Interaction(BaseModel):
    """What the mastery engine receives at runtime (same inputs GlassKT trains on)."""
    concept_id: ConceptId
    required_concept_ids: list[ConceptId]
    is_step_correct: Literal[1, 0, -1]
    estimated_difficulty: float = Field(default=0.0, ge=-1.0, le=1.0)


class EvaluateResponse(BaseModel):
    """Frozen response of POST /api/v1/evaluate-prompt."""
    identified_concept_id: ConceptId
    identified_concept_name: str
    bottleneck_concept_id: ConceptId
    bottleneck_concept_name: str
    updated_mastery_vector: MasteryVector
    prompt_level: int = Field(ge=1, le=4)
    csi_score: Unit
    lis_score: Unit
    xp_awarded: int = Field(ge=0)
    total_xp: int = Field(ge=0)
    affect_state: AffectState
    rl_action_type: RLAction
    pedagogical_instruction: str
    suggested_upgrade_prompt: str


PromptEvaluationRequest = EvaluateRequest
PromptEvaluationResponse = EvaluateResponse


class HistoryEntry(BaseModel):
    timestamp: str
    prompt: str
    concept_id: ConceptId
    concept_name: str
    is_step_correct: Literal[1, 0, -1]
    csi_score: Unit
    lis_score: Unit
    prompt_level: int = Field(ge=1, le=4)
    xp_awarded: int = Field(ge=0)
    affect_state: AffectState
    rl_action_type: RLAction


class StudentProfile(BaseModel):
    """Stored student state and the body of GET /api/v1/student/{id}/profile.
    Defaults are the cold start: mastery 0.50 on all 15 concepts, XP 0, streak 0."""
    student_id: str
    total_xp: int = COLD_START_XP
    error_streak: int = COLD_START_ERROR_STREAK
    mastery_vector: MasteryVector = Field(default_factory=lambda: [COLD_START_MASTERY] * NUM_CONCEPTS)
    current_level: Optional[int] = None
    bottleneck_concept_id: Optional[ConceptId] = None
    bottleneck_concept_name: Optional[str] = None
    affect_state: Optional[AffectState] = None
    history: list[HistoryEntry] = Field(default_factory=list)

    @field_validator("error_streak")
    @classmethod
    def _non_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError("error_streak must be >= 0")
        return v

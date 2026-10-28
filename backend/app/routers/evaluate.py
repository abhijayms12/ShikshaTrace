from fastapi import APIRouter, Request

from shared.schemas import PromptEvaluationRequest, PromptEvaluationResponse

router = APIRouter(prefix="/api/v1", tags=["evaluate"])


@router.post("/evaluate-prompt", response_model=PromptEvaluationResponse, operation_id="evaluate_student_prompt")
def evaluate_prompt(body: PromptEvaluationRequest, request: Request) -> PromptEvaluationResponse:
    """Evaluate a student's message, score diagnostic metrics, update knowledge state, and return pedagogical instruction."""
    return request.app.state.pipeline.evaluate(body)

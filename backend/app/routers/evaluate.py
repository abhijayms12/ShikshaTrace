from fastapi import APIRouter, Request

from shared.schemas import EvaluateRequest, EvaluateResponse

router = APIRouter(prefix="/api/v1", tags=["evaluate"])


@router.post("/evaluate-prompt", response_model=EvaluateResponse, operation_id="evaluate_student_prompt")
def evaluate_prompt(body: EvaluateRequest, request: Request) -> EvaluateResponse:
    """Called by the Custom GPT on every student message."""
    return request.app.state.pipeline.evaluate(body)

import re
from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from backend.app.auth import get_optional_user
from backend.app.config import get_settings
from backend.app.vision import extract_math_from_image
from shared.schemas import PromptEvaluationRequest, PromptEvaluationResponse

router = APIRouter(prefix="/api/v1", tags=["evaluate"])


class TutorReplyRequest(BaseModel):
    current_prompt: str
    pedagogical_instruction: str
    chat_history_summary: str = ""
    affect_state: str = "confident"
    concept_name: str = ""
    prompt_level: int = 1
    rl_action_type: str = ""


class TutorReplyResponse(BaseModel):
    reply: str


class EvaluateImageRequest(BaseModel):
    student_id: str = Field(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")
    image_data_url: str = Field(..., min_length=32)
    caption: str = Field(default="", max_length=1000)
    chat_history_summary: str = Field(default="", max_length=2000)


class EvaluateImageResponse(PromptEvaluationResponse):
    extracted_text: str
    vision_provider: str = ""


def _fallback_student_reply(instruction: str) -> str:
    """Convert internal directive string into warm student-facing text if LLM is unavailable."""
    question_match = re.search(r"(?:Useful guiding question:|Ask:)\s*(.+?)(?:The student's step|Rules:|$)", instruction)
    question = question_match.group(1).strip() if question_match else "Can you share your first step in writing?"
    if "Politely refuse" in instruction:
        return f"I can't give you the final answer directly, because working through it step by step will help you master it! {question}"
    if "misconception" in instruction.lower():
        return f"Let's pause and check one key detail in your reasoning together. {question}"
    if "ready to move on" in instruction.lower():
        return f"Nice work on that concept! Let's take the next step forward: {question}"
    return f"Let's work through this step by step together! {question}"


def _sync_oauth_identity(request: Request, user: dict | None) -> None:
    """Persist verified Google OAuth email/name/avatar into students table (cached once per process)."""
    if not user or not user.get("student_id"):
        return
    store = getattr(request.app.state.pipeline, "store", None)
    if store is not None and hasattr(store, "upsert_student_identity"):
        store.upsert_student_identity(
            student_id=user["student_id"],
            email=user.get("email", ""),
            display_name=user.get("name", ""),
            avatar_url=user.get("picture", ""),
            auth_provider="google",
        )


@router.post("/evaluate-prompt", response_model=PromptEvaluationResponse, operation_id="evaluate_student_prompt")
def evaluate_prompt(
    body: PromptEvaluationRequest,
    request: Request,
    user: dict | None = Depends(get_optional_user),
) -> PromptEvaluationResponse:
    """Evaluate a student's message, score diagnostic metrics, update knowledge state, and return pedagogical instruction."""
    if user is not None:
        # Enforce authenticated student identity & sync OAuth profile metadata
        _sync_oauth_identity(request, user)
        body = body.model_copy(update={"student_id": user["student_id"]})
    return request.app.state.pipeline.evaluate(body)


@router.post("/evaluate-image", response_model=EvaluateImageResponse, operation_id="evaluate_student_image")
def evaluate_image(
    body: EvaluateImageRequest,
    request: Request,
    user: dict | None = Depends(get_optional_user),
) -> EvaluateImageResponse:
    """Transcribe a photo of handwritten math steps via Vision LLM and run the full Socratic pipeline."""
    _sync_oauth_identity(request, user)
    student_id = user["student_id"] if user is not None else body.student_id
    vision_out = extract_math_from_image(
        image_data_url=body.image_data_url,
        caption=body.caption,
        settings=get_settings(),
    )
    extracted = vision_out["extracted_text"]
    combined_prompt = (
        f"{body.caption.strip()}\n[From uploaded photo]: {extracted}".strip()
        if body.caption.strip()
        else f"[From uploaded photo]: {extracted}"
    )
    eval_req = PromptEvaluationRequest(
        student_id=student_id,
        current_prompt=combined_prompt[:2000],
        chat_history_summary=body.chat_history_summary,
    )
    eval_resp = request.app.state.pipeline.evaluate(eval_req)
    return EvaluateImageResponse(
        **eval_resp.model_dump(),
        extracted_text=extracted,
        vision_provider=vision_out.get("provider", ""),
    )


@router.post("/tutor-reply", response_model=TutorReplyResponse)
def tutor_reply(
    body: TutorReplyRequest,
    request: Request,
    user: dict | None = Depends(get_optional_user),
) -> TutorReplyResponse:
    """Synthesize a warm, student-facing Socratic message following pedagogical_instruction."""
    pipeline = request.app.state.pipeline
    evaluator = getattr(pipeline, "evaluator", None)
    client = getattr(evaluator, "client", None)

    if client is not None and hasattr(client, "client") and hasattr(client, "model"):
        try:
            system_msg = (
                "You are ShikshaTrace, a warm, empathetic CBSE Class 10 Maths Socratic tutor speaking directly "
                "to a student (2nd person 'you'). Follow the Pedagogical Directive strictly:\n"
                "1. NEVER reveal the final numerical answer or solve the problem for the student.\n"
                "2. NEVER agree with wrong algebra or arithmetic.\n"
                "3. Stay on the student's CURRENT math equation from the recent context until they solve or "
                "correct it; do NOT randomly switch to a brand-new equation if they are mid-problem.\n"
                "4. Respond naturally to the student's actual step using clean LaTeX math ($...$).\n"
                "5. Keep your response concise (2-4 sentences) and end with ONE clear guiding question."
            )
            user_msg = (
                f"Concept: {body.concept_name}\n"
                f"Student Affect: {body.affect_state} | Action: {body.rl_action_type}\n"
                f"Recent Context: {body.chat_history_summary or 'None'}\n"
                f"Student just said: {body.current_prompt}\n"
                f"Pedagogical Directive to follow: {body.pedagogical_instruction}"
            )
            resp = client.client.chat.completions.create(
                model=client.model,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.4,
                max_tokens=450,
            )
            text = resp.choices[0].message.content or ""
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
            if text:
                return TutorReplyResponse(reply=text)
        except Exception:
            pass

    return TutorReplyResponse(reply=_fallback_student_reply(body.pedagogical_instruction))

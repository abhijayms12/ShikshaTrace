from fastapi import APIRouter, Path, Request

from shared.schemas import StudentProfile

router = APIRouter(prefix="/api/v1/student", tags=["student"])

StudentId = Path(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")


@router.get("/{student_id}/profile", response_model=StudentProfile)
def get_profile(request: Request, student_id: str = StudentId) -> StudentProfile:
    """Retrieve student's current mastery vector, total XP, current level, affect, and history log. Unknown students return cold start."""
    return request.app.state.pipeline.store.get_student_state(student_id)


@router.post("/{student_id}/reset", response_model=StudentProfile)
def reset_student(request: Request, student_id: str = StudentId) -> StudentProfile:
    """Reset a student's state to cold start defaults for live demos."""
    return request.app.state.pipeline.store.reset_student_state(student_id)

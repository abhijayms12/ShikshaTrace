from fastapi import APIRouter, Depends, HTTPException, Path, Request, status

from backend.app.auth import get_optional_user
from shared.schemas import StudentProfile

router = APIRouter(prefix="/api/v1/student", tags=["student"])

StudentId = Path(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")


def _assert_student_access(student_id: str, user: dict | None) -> None:
    """When authenticated, prevent a student from reading or resetting another student's profile."""
    if user is not None and user.get("student_id") != student_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: you can only access your own student profile.",
        )


@router.get("/{student_id}/profile", response_model=StudentProfile)
def get_profile(
    request: Request,
    student_id: str = StudentId,
    user: dict | None = Depends(get_optional_user),
) -> StudentProfile:
    """Retrieve student's current mastery vector, total XP, current level, affect, and history log. Unknown students return cold start."""
    _assert_student_access(student_id, user)
    return request.app.state.pipeline.store.get_student_state(student_id)


@router.post("/{student_id}/reset", response_model=StudentProfile)
def reset_student(
    request: Request,
    student_id: str = StudentId,
    user: dict | None = Depends(get_optional_user),
) -> StudentProfile:
    """Reset a student's state to cold start defaults for live demos."""
    _assert_student_access(student_id, user)
    return request.app.state.pipeline.store.reset_student_state(student_id)

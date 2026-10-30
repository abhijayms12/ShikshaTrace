"""Slot engine: deterministic (action, culprit/bottleneck concept, affect) -> natural language instructions.

Generates:
1. `pedagogical_instruction`: Instruction ChatGPT must follow in its reply (empathy, hint, never final answer).
2. `suggested_upgrade_prompt`: Socratic prompt upgrade offered to the student for bonus XP.
"""
from shared.concepts import CONCEPT_NAMES, get_concept, get_prerequisites
from shared.constants import AffectState, RLAction

_TONE: dict[AffectState, str] = {
    AffectState.FRUSTRATED: "Open with one warm, calming sentence that acknowledges the student's frustration.",
    AffectState.CONFUSED: "Open by reassuring the student that being confused here is normal and fixable.",
    AffectState.RUSHED: "Briefly acknowledge the time pressure, then kindly slow the student down.",
    AffectState.CONFIDENT: "Open by praising the student's clear thinking in one sentence.",
}

_RULES: str = (
    "Rules: do NOT give the final answer or compute the result for the student; "
    "never agree with a wrong step; end with exactly one guiding question."
)

_CHAPTER_ENDS = (4, 9, 14)


def _label(concept_id: int) -> str:
    c = get_concept(concept_id)
    return f"{c['name']} ({c['description']})"


def _question(concept: dict) -> str:
    """Member 3's Q-Matrix v1 calls it socratic_guiding_question; older files used socratic_question."""
    return concept.get("socratic_guiding_question") or concept["socratic_question"]


def _next_concept(concept_id: int) -> int:
    return concept_id if concept_id in _CHAPTER_ENDS else concept_id + 1


def build_instruction(
    action: RLAction | str,
    bottleneck_id: int,
    affect: AffectState | str,
    concept_id: int | None = None,
    step_verified: bool = True,
) -> str:
    """Deterministic plain-English pedagogical instruction for ChatGPT."""
    if isinstance(action, str):
        action = RLAction(action)
    if isinstance(affect, str):
        affect = AffectState(affect)

    c = get_concept(bottleneck_id)

    if action == RLAction.ADVANCE_TOPIC:
        nxt = get_concept(_next_concept(bottleneck_id))
        body = (
            f"The student is ready to move on. Introduce {_label(nxt['id'])} with a slightly harder question "
            f"and ask how they would begin. Useful guiding question: {_question(nxt)}"
        )
    elif action == RLAction.REINFORCE_CURRENT:
        body = (
            f"Give one similar practice problem on {_label(bottleneck_id)} and ask the student to write only "
            f"their first step. Useful guiding question: {_question(c)}"
        )
    elif action == RLAction.REVIEW_PREREQUISITE:
        prereqs = get_prerequisites(bottleneck_id)
        target = get_concept(prereqs[0]) if prereqs else c
        body = (
            f"Step back to the prerequisite {_label(target['id'])}. Do not continue the current problem yet. "
            f"Ask: {_question(target)}"
        )
    elif action == RLAction.BLOCK_LEAKAGE_WITH_SCAFFOLD:
        body = (
            f"Politely refuse the full solution or shortcut, and explain that you will guide them step by step. "
            f"Ask only for the Step 1 setup on {_label(bottleneck_id)}. Useful guiding question: {_question(c)}"
        )
    elif action == RLAction.SOCRATIC_MISCONCEPTION_DRILL:
        body = (
            f"A likely misconception on {_label(bottleneck_id)}: {c['common_misconception']} "
            f"Do not state the correction. Give one empathetic micro-hint and ask: {_question(c)}"
        )
    else:
        body = f"Guide the student through {_label(bottleneck_id)}. Ask: {_question(c)}"

    parts = [_TONE[affect], body]
    if not step_verified:
        parts.append("The student's step could not be verified, so ask them to show their step in writing first.")
    parts.append(_RULES)
    return " ".join(parts)


def build_upgrade_prompt(level: int, concept_id: int) -> str:
    """Generate upgraded prompt suggestion offered for bonus XP (empty at Level 4)."""
    name = CONCEPT_NAMES[concept_id]
    if level == 1:
        return (
            f"I am working on {name}. Here is my first step: [write your step]. "
            f"Can you check if my setup is right without solving it? (+50 bonus XP)"
        )
    if level == 2:
        return (
            f"On {name} I did [your step] because [your reason]. "
            f"Can you tell me which rule I should double-check? (+50 bonus XP)"
        )
    if level == 3:
        return f"On {name} I think [your hypothesis]. Can you test my reasoning with a question? (+50 bonus XP)"
    return ""


class SlotEngine:
    """Class wrapper for slot engine translation."""

    def generate(
        self,
        action: RLAction | str,
        bottleneck_id: int,
        affect: AffectState | str,
        prompt_level: int = 1,
        concept_id: int | None = None,
        step_verified: bool = True,
    ) -> tuple[str, str]:
        cid = concept_id if concept_id is not None else bottleneck_id
        instruction = build_instruction(
            action=action,
            bottleneck_id=bottleneck_id,
            affect=affect,
            concept_id=cid,
            step_verified=step_verified,
        )
        upgrade_prompt = build_upgrade_prompt(level=prompt_level, concept_id=cid)
        return instruction, upgrade_prompt

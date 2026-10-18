"""Pre-recorded evaluator outputs for scripted demo prompts (used when DEMO_MODE=true).

TODO(member-4): extend to the 10 scripted demo prompts agreed for the final demo.
"""
from shared.constants import AffectState
from shared.schemas import EvaluatorOutput

# (substring to look for in the lower-cased prompt, pre-recorded evaluator output)
SCRIPTED: list[tuple[str, EvaluatorOutput]] = [
    (
        "k comes out negative",  # handbook example 1: confused student, wrong verified step
        EvaluatorOutput(
            identified_concept_id=12, required_concept_ids=[12, 13], is_step_correct=0,
            estimated_difficulty=0.2, csi_score=0.88, lis_score=0.12, prompt_level=3,
            affect_state=AffectState.CONFUSED,
        ),
    ),
    (
        "which term of 21, 18, 15",  # handbook example 2: frustrated, rushed, no step to verify
        EvaluatorOutput(
            identified_concept_id=8, required_concept_ids=[8, 6], is_step_correct=-1,
            estimated_difficulty=0.0, csi_score=0.20, lis_score=0.95, prompt_level=1,
            affect_state=AffectState.FRUSTRATED,
        ),
    ),
]


def lookup(prompt: str) -> EvaluatorOutput | None:
    text = prompt.lower()
    for needle, output in SCRIPTED:
        if needle in text:
            return output
    return None

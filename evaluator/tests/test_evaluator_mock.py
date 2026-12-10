from evaluator.mock import MockPromptEvaluator
from shared.constants import compute_level, compute_xp


def test_concept_detection():
    e = MockPromptEvaluator()
    assert e.evaluate("how do I use the distance formula?").identified_concept_id == 10
    assert e.evaluate("is it collinear?").identified_concept_id == 11


def test_no_work_means_unverifiable():
    assert MockPromptEvaluator().evaluate("what is the midpoint formula?").is_step_correct == -1


def test_output_levels_match_contract_rules():
    e = MockPromptEvaluator()
    for p in ("give me the full solution fast", "I think d = 18 - 21 = -3 so d is negative, let me check", "help"):
        out = e.evaluate(p)
        assert out.prompt_level in (1, 2, 3, 4)
        assert compute_xp(out.prompt_level, out.csi_score, out.lis_score) >= 5
        assert out.prompt_level == compute_level(out.csi_score, out.lis_score, "i think" in p or "let me check" in p)


def test_groq_evaluator_step_verdict_and_sympy_override():
    from evaluator.prompt_evaluator import GroqPromptEvaluator

    ev = GroqPromptEvaluator.__new__(GroqPromptEvaluator)

    # 1. SymPy overrides step_verdict when algebraic expressions are verifiable
    out_sympy = ev._clean(
        {
            "prompt_category": "STEP_ATTEMPT",
            "identified_concept_id": 2,
            "required_concept_ids": [1, 2],
            "csi_score": 0.8,
            "lis_score": 0.1,
            "affect_state": "confident",
            "student_lhs_expr": "(x-2)*(x-3)",
            "student_rhs_expr": "x**2-5*x+6",
            "step_verdict": 0,
        },
        "I factored it as (x-2)(x-3)",
        None,
    )
    assert out_sympy.is_step_correct == 1

    # 2. Short Socratic sub-step reply without lhs/rhs falls back to step_verdict
    out_socratic_ok = ev._clean(
        {
            "prompt_category": "STEP_ATTEMPT",
            "identified_concept_id": 1,
            "required_concept_ids": [1],
            "csi_score": 0.65,
            "lis_score": 0.1,
            "affect_state": "confident",
            "student_lhs_expr": None,
            "student_rhs_expr": None,
            "step_verdict": 1,
        },
        "okay -3 and -2 then?",
        None,
    )
    assert out_socratic_ok.is_step_correct == 1

    out_socratic_wrong = ev._clean(
        {
            "prompt_category": "STEP_ATTEMPT",
            "identified_concept_id": 1,
            "required_concept_ids": [1],
            "csi_score": 0.55,
            "lis_score": 0.1,
            "affect_state": "confused",
            "student_lhs_expr": None,
            "student_rhs_expr": None,
            "step_verdict": 0,
        },
        "3 and 2?",
        None,
    )
    assert out_socratic_wrong.is_step_correct == 0

    # 3. Conceptual doubt stays -1 even if step_verdict is set
    out_doubt = ev._clean(
        {
            "prompt_category": "CONCEPTUAL_DOUBT",
            "identified_concept_id": 1,
            "required_concept_ids": [1],
            "csi_score": 0.4,
            "lis_score": 0.1,
            "affect_state": "confused",
            "student_lhs_expr": None,
            "student_rhs_expr": None,
            "step_verdict": 1,
        },
        "why do we split the middle term?",
        None,
    )
    assert out_doubt.is_step_correct == -1

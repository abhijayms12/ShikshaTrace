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

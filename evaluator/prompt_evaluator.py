"""Real Groq-backed evaluator (Member 3). Implements the PromptEvaluator protocol.

TODO(member-3): call groq_client with a strict system prompt and the EvaluatorOutput schema,
then ground correctness with verifier.verify_step (return -1 when it cannot be verified).
"""
from shared.schemas import EvaluatorOutput


class GroqPromptEvaluator:
    def __init__(self):
        raise NotImplementedError("TODO(member-3): needs GROQ_API_KEY and the Groq client")

    def evaluate(self, current_prompt: str, chat_history_summary: str = "") -> EvaluatorOutput:
        raise NotImplementedError("TODO(member-3)")

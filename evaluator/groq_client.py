"""Small synchronous Groq client with account-aware chat model selection."""
import asyncio
import json
import os
import re
import time
from typing import Any


PREFERRED_MODELS = (
    "llama-3.3-70b-versatile",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "qwen/qwen3-32b",
    "qwen/qwen3.8-27b",
    "gemma2-9b-it",
    "llama3-70b-8192",
)
NON_CHAT_MARKERS = ("whisper", "tts", "guard", "embed", "vision", "playai", "orpheus", "speech", "audio")


class GroqClient:
    """Select an enabled text model once and perform cached JSON-mode requests."""

    def __init__(self, api_key: str | None = None, model_name: str | None = None):
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass
        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY is required when USE_REAL_EVALUATOR=true")
        try:
            from groq import Groq
        except ImportError as exc:
            raise RuntimeError("Install the 'groq' package to enable the real evaluator") from exc
        self.client = Groq(api_key=key)
        self.model = model_name or self._select_model()

    def _select_model(self) -> str:
        try:
            available = [model.id for model in self.client.models.list().data]
        except Exception as exc:
            raise RuntimeError(f"Could not list Groq models for this key: {exc}") from exc
        chat = [m for m in available if not any(marker in m.lower() for marker in NON_CHAT_MARKERS)]
        for candidate in PREFERRED_MODELS:
            if candidate in chat:
                print(f"[GROQ] Auto-selected active model on your account: {candidate}")
                return candidate
        candidates = [m for m in chat if any(name in m.lower() for name in ("llama", "qwen", "gemma", "deepseek"))]
        if candidates:
            print(f"[GROQ] Auto-selected available chat model on your account: {candidates[0]}")
            return candidates[0]
        raise RuntimeError("No supported text/instruct chat model is enabled for this Groq key")

    def extract_json(self, system_prompt: str, user_prompt: str, max_retries: int = 3) -> dict[str, Any]:
        use_json_mode = True
        for attempt in range(max_retries):
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0,
                "max_tokens": 700,
            }
            if use_json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            try:
                response = self.client.chat.completions.create(**kwargs)
                content = response.choices[0].message.content or ""
                content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.IGNORECASE)
                content = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", content, flags=re.IGNORECASE)
                left, right = content.find("{"), content.rfind("}")
                if left < 0 or right < left:
                    raise ValueError("Groq response did not contain a JSON object")
                data = json.loads(content[left : right + 1])
                if not isinstance(data, dict):
                    raise ValueError("Groq response JSON must be an object")
                return data
            except Exception as exc:
                message = str(exc)
                if use_json_mode and ("response_format" in message.lower() or "400" in message):
                    use_json_mode = False
                    continue
                if "model_terms_required" in message or "model_not_found" in message:
                    raise RuntimeError(f"Selected Groq model is not usable: {message}") from exc
                if attempt + 1 == max_retries:
                    raise RuntimeError(f"Groq extraction failed after {max_retries} attempts: {message}") from exc
                time.sleep(0.5 * (2**attempt))
        raise RuntimeError("Groq extraction failed")

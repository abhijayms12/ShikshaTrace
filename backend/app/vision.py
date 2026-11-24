"""Multimodal photo-to-math transcription for ShikshaTrace.

Accepts a base64 image data URL (handwritten math steps, notebook photos, or
geometry diagrams) and transcribes the student's work verbatim into text/LaTeX
so the existing Evaluator + SymPy verifier + GlassKT pipeline can grade it.

Provider priority (all via existing httpx / groq SDK — zero extra packages):
1. Groq Vision (if a vision-capable model is enabled on GROQ_API_KEY)
2. Google Gemini Vision REST API (GEMINI_API_KEY — free tier, strong math OCR)
3. OpenAI Vision REST API (OPENAI_API_KEY)
"""
from __future__ import annotations

import base64
import os
import re
from typing import Any

import httpx
from fastapi import HTTPException, status

from backend.app.config import Settings

MAX_IMAGE_BYTES = 5 * 1024 * 1024  # 5 MB decoded limit
ALLOWED_MIME_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp"}

GROQ_VISION_CANDIDATES = (
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "llama-3.2-11b-vision-preview",
    "llama-3.2-90b-vision-preview",
)

VISION_MATH_PROMPT = (
    "You are a precise CBSE Class 10 Mathematics OCR transcriber. "
    "Transcribe ALL handwritten or printed mathematical equations, intermediate steps, "
    "and geometry diagram labels visible in this image into plain text with standard ASCII/LaTeX math.\n"
    "CRITICAL RULES:\n"
    "1. Preserve the student's EXACT work, including any algebraic or sign mistakes — DO NOT correct their errors.\n"
    "2. Do NOT solve the problem or give hints.\n"
    "3. Output ONLY the clean transcription of what is written in the image (2-6 lines max)."
)


def parse_image_data_url(image_data_url: str) -> tuple[str, str]:
    """Validate a data:image/...;base64,... string and return (mime_type, raw_base64)."""
    match = re.match(r"^data:(image/[a-zA-Z0-9.+-]+);base64,(.+)$", image_data_url.strip(), re.DOTALL)
    if not match:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid image format. Expected a base64 data URL (PNG, JPEG, or WebP).",
        )
    mime_type = match.group(1).lower()
    if mime_type == "image/jpg":
        mime_type = "image/jpeg"
    if mime_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported image type '{mime_type}'. Allowed: PNG, JPEG, WebP.",
        )

    b64_data = re.sub(r"\s+", "", match.group(2))
    try:
        raw_bytes = base64.b64decode(b64_data, validate=True)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Corrupted base64 image payload.",
        ) from exc

    if len(raw_bytes) == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded image is empty.")
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Image exceeds the 5 MB size limit. Please upload a smaller photo.",
        )
    return mime_type, b64_data


def _try_groq_vision(mime_type: str, b64_data: str, caption: str, settings: Settings) -> dict[str, Any] | None:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        from groq import Groq
    except ImportError:
        return None

    client = Groq(api_key=api_key)
    model_id = settings.vision_model
    if not model_id:
        try:
            available = {m.id for m in client.models.list().data}
            model_id = next((m for m in GROQ_VISION_CANDIDATES if m in available), "")
        except Exception:
            return None
    if not model_id:
        return None

    prompt = VISION_MATH_PROMPT
    if caption:
        prompt += f"\nStudent note attached to photo: {caption}"

    resp = client.chat.completions.create(
        model=model_id,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64_data}"}},
                ],
            }
        ],
        temperature=0.0,
        max_tokens=400,
    )
    text = (resp.choices[0].message.content or "").strip()
    if not text:
        return None
    return {"extracted_text": text, "provider": "groq", "model": model_id}


def _try_gemini_vision(mime_type: str, b64_data: str, caption: str, settings: Settings) -> dict[str, Any] | None:
    api_key = settings.gemini_api_key or os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    candidates = []
    for m in (
        settings.gemini_vision_model,
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash",
        "gemini-3.8-flash",
        "gemini-flash-latest",
        "gemini-2.5-flash-lite",
    ):
        if m and m not in candidates:
            candidates.append(m)

    prompt = VISION_MATH_PROMPT
    if caption:
        prompt += f"\nStudent note attached to photo: {caption}"

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": mime_type, "data": b64_data}},
                ]
            }
        ],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 400},
    }
    last_error = ""
    with httpx.Client(timeout=45.0) as client:
        for model_id in candidates:
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={api_key}"
                resp = client.post(url, json=payload)
                if resp.status_code != 200:
                    last_error = f"{model_id} -> HTTP {resp.status_code}"
                    continue
                data = resp.json()
                cands = data.get("candidates") or []
                if not cands:
                    last_error = f"{model_id} -> empty candidates"
                    continue
                parts = cands[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts).strip()
                if text:
                    return {"extracted_text": text, "provider": "gemini", "model": model_id}
            except Exception as exc:
                last_error = f"{model_id} -> {type(exc).__name__}"
                continue
    if last_error:
        raise RuntimeError(f"Gemini Vision failed ({last_error})")
    return None


def _try_openai_vision(mime_type: str, b64_data: str, caption: str) -> dict[str, Any] | None:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None

    prompt = VISION_MATH_PROMPT
    if caption:
        prompt += f"\nStudent note attached to photo: {caption}"

    with httpx.Client(timeout=25.0) as client:
        resp = client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": "gpt-4o-mini",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64_data}"}},
                        ],
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 400,
            },
        )
        if resp.status_code != 200:
            return None
        text = (resp.json()["choices"][0]["message"]["content"] or "").strip()
        if not text:
            return None
        return {"extracted_text": text, "provider": "openai", "model": "gpt-4o-mini"}


def extract_math_from_image(
    image_data_url: str,
    caption: str = "",
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Validate and transcribe a math photo using the first available Vision LLM provider."""
    mime_type, b64_data = parse_image_data_url(image_data_url)
    cfg = settings or Settings()

    for extractor in (
        lambda: _try_groq_vision(mime_type, b64_data, caption, cfg),
        lambda: _try_gemini_vision(mime_type, b64_data, caption, cfg),
        lambda: _try_openai_vision(mime_type, b64_data, caption),
    ):
        try:
            result = extractor()
            if result:
                return result
        except Exception:
            continue

    if cfg.demo_mode:
        fallback_text = caption.strip() or "For x^2 - 5x + 6 = 0, I factored it as (x - 2)(x - 3) = 0."
        return {"extracted_text": fallback_text, "provider": "demo_fallback", "model": "demo"}

    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail=(
            "No Vision model is configured for photo transcription. "
            "Add a free GEMINI_API_KEY in .env (recommended) or enable a Groq Vision model."
        ),
    )

"""Retrieval-grounded reply generation."""

import logging
import time

import google.generativeai as genai

from generation.config import GEMINI_API_KEY_ENV, MODEL_NAME, default_api_key
from generation.prompts import build_generation_prompt
from generation.retrieval import get_retriever

_CURRENT_API_KEY = None
_MODEL = None


def _get_model(api_key):
    global _CURRENT_API_KEY, _MODEL

    if api_key != _CURRENT_API_KEY:
        genai.configure(api_key=api_key)
        _MODEL = genai.GenerativeModel(MODEL_NAME)
        _CURRENT_API_KEY = api_key

    return _MODEL


def generate_reply(
    email,
    tone="Professional",
    length="medium",
    additional_instruction="",
    api_key=None,
    use_retrieval=True,
    k=3,
    exclude_id=None,
):
    key = (api_key or "").strip() or default_api_key()

    if not key:
        return {
            "success": False,
            "error": f"No Gemini API key provided. Set {GEMINI_API_KEY_ENV} or pass api_key.",
        }

    email = email.strip()

    retrieved_examples = []
    grounded = False

    if use_retrieval:
        try:
            retrieved_examples = get_retriever().retrieve(email, k=k, exclude_id=exclude_id)
            grounded = len(retrieved_examples) > 0
        except Exception as e:
            logging.warning("Retrieval failed, falling back to zero-shot: %s", e)
            retrieved_examples = []
            grounded = False

    prompt = build_generation_prompt(
        email=email,
        tone=tone,
        length=length,
        additional_instruction=additional_instruction,
        examples=retrieved_examples,
    )

    model = _get_model(key)

    for attempt in range(3):
        try:
            response = model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.3,
                    top_p=0.9,
                    top_k=40,
                ),
            )

            if not response.text or not response.text.strip():
                return {"success": False, "error": "Gemini returned an empty response."}

            return {
                "success": True,
                "reply": response.text.strip(),
                "model": MODEL_NAME,
                "grounded": grounded,
                "retrieved_examples": [
                    {k: v for k, v in ex.items() if k not in ("incoming_email", "ideal_reply")}
                    for ex in retrieved_examples
                ],
            }

        except Exception as e:
            error = str(e).lower()
            logging.error(error)

            if any(s in error for s in ("api key", "permission_denied", "invalid", "authentication")):
                return {"success": False, "error": "Invalid Gemini API Key."}

            if any(s in error for s in ("429", "quota", "resource_exhausted", "rate limit")):
                return {"success": False, "error": "Gemini API quota exhausted."}

            if any(s in error for s in ("500", "503", "internal")):
                wait = min(2**attempt, 10)
                time.sleep(wait)
                continue

            return {"success": False, "error": str(e)}

    return {"success": False, "error": "Maximum retries exceeded."}

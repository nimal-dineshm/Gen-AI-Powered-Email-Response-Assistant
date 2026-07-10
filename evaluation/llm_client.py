"""Small shared helper for evaluation scripts that call Gemini directly
(coverage/hallucination check, qualitative judge). Keeps one model-instance
cache per API key so repeated calls in a batch run don't reconfigure the
SDK on every item.
"""

import json

import google.generativeai as genai

from generation.config import MODEL_NAME, default_api_key

_cache = {}


def get_model(api_key=None):
    key = (api_key or "").strip() or default_api_key()

    if not key:
        raise RuntimeError("No Gemini API key available for evaluation calls.")

    if key not in _cache:
        genai.configure(api_key=key)
        _cache[key] = genai.GenerativeModel(MODEL_NAME)

    return _cache[key]


def call_json(prompt, api_key=None, max_retries=3):
    """Call Gemini and parse a JSON object out of the response text.

    Strips markdown code fences if the model wraps its JSON in them despite
    being asked not to. Returns None if every attempt fails to parse.
    """
    try:
        model = get_model(api_key)
    except RuntimeError:
        return None

    for _ in range(max_retries):
        try:
            response = model.generate_content(prompt)
            text = response.text.strip()

            if text.startswith("```"):
                text = text.split("\n", 1)[1]
                text = text.rsplit("```", 1)[0]

            return json.loads(text)
        except Exception:
            continue

    return None

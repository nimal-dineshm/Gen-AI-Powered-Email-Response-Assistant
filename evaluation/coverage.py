"""Coverage + hallucination check: the most legible "accuracy" signal for a
reply. One Gemini call does three things at once (extraction, coverage
classification, hallucination scan) rather than three separate calls, since
they all need to read the same two texts and splitting them would double
latency/cost for no accuracy benefit.
"""

from evaluation.llm_client import call_json

COVERAGE_PROMPT = """You are auditing whether an email reply addresses everything the sender asked for.

Incoming Email:
{incoming_email}

Generated Reply:
{generated_reply}

Step 1: List the distinct questions, requests, or action items ("asks") the
sender raised. Keep each ask atomic and non-overlapping. Ignore greetings and
pleasantries that aren't actually asks.

Step 2: For each ask, judge whether the reply "answered" (fully addresses it),
"partial" (acknowledges but is incomplete or vague), or "missed" (not
addressed at all).

Step 3: Note any specific fact, number, date, policy detail, or commitment
stated in the reply that does NOT appear in and cannot be reasonably inferred
from the incoming email (a possible hallucination).

Return ONLY valid JSON in this exact shape, no markdown, no explanation:

{{
  "asks": [{{"ask": "...", "status": "answered"}}],
  "hallucinations": ["..."],
  "notes": "one or two sentence overall explanation"
}}
"""


def _hallucination_score(n_hallucinations):
    if n_hallucinations <= 0:
        return 1.0
    if n_hallucinations == 1:
        return 0.5
    return 0.0


def check_coverage(incoming_email, generated_reply, api_key=None):
    prompt = COVERAGE_PROMPT.format(
        incoming_email=incoming_email,
        generated_reply=generated_reply,
    )

    result = call_json(prompt, api_key=api_key)

    if result is None:
        return {
            "success": False,
            "error": "Coverage check failed to return parseable JSON.",
        }

    asks = result.get("asks", [])
    hallucinations = result.get("hallucinations", [])

    if not asks:
        coverage_score = 1.0  # nothing was asked (e.g. a thank-you note) -> nothing to miss
    else:
        answered = sum(1 for a in asks if a.get("status") == "answered")
        partial = sum(1 for a in asks if a.get("status") == "partial")
        coverage_score = (answered + 0.5 * partial) / len(asks)

    return {
        "success": True,
        "asks": asks,
        "hallucinations": hallucinations,
        "notes": result.get("notes", ""),
        "coverage_score": round(coverage_score, 4),
        "hallucination_score": _hallucination_score(len(hallucinations)),
    }

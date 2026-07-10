"""LLM-as-judge: qualitative rubric scoring (professionalism, tone match,
grammar, conciseness) plus the coverage/hallucination check from
evaluation/coverage.py, merged into one row per reply. Two Gemini calls per
item (qualitative + coverage) -- kept as two prompts rather than one because
they ask the model to reason about different things (subjective tone/quality
vs. structured ask-by-ask coverage) and conflating them risks it doing to
neither.

Usage:
    python -m evaluation.llm_judge
"""

import json
import time

import pandas as pd
from tqdm import tqdm

from evaluation.coverage import check_coverage
from evaluation.llm_client import call_json
from generation.config import GENERATED_REPLIES_PATH, RESULTS_DIR, SECONDS_PER_REQUEST

OUTPUT_FILE = RESULTS_DIR / "judge_scores.csv"

QUALITATIVE_PROMPT = """You are an expert evaluator of professional business emails.

Evaluate ONLY the generated reply below, on a scale of 1 to 10 for each
category.

Incoming Email:
{incoming_email}

Generated Reply:
{generated_reply}

Evaluation Criteria (1-10 each):
1. professionalism
2. tone_match (does it match the requested tone: {tone})
3. grammar
4. conciseness

Return ONLY valid JSON in this exact shape, no markdown, no explanation:

{{
  "professionalism": 9,
  "tone_match": 8,
  "grammar": 10,
  "conciseness": 8,
  "feedback": "one or two sentence explanation of the score"
}}
"""


def judge_reply(incoming_email, generated_reply, tone, api_key=None):
    prompt = QUALITATIVE_PROMPT.format(
        incoming_email=incoming_email,
        generated_reply=generated_reply,
        tone=tone,
    )
    qualitative = call_json(prompt, api_key=api_key)
    if qualitative is None:
        return None

    time.sleep(SECONDS_PER_REQUEST)

    coverage = check_coverage(incoming_email, generated_reply, api_key=api_key)
    if not coverage.get("success"):
        return None

    return {
        "professionalism": qualitative.get("professionalism"),
        "tone_match": qualitative.get("tone_match"),
        "grammar": qualitative.get("grammar"),
        "conciseness": qualitative.get("conciseness"),
        "feedback": qualitative.get("feedback", ""),
        "coverage_score": coverage["coverage_score"],
        "hallucination_score": coverage["hallucination_score"],
        "asks": coverage["asks"],
        "hallucinations": coverage["hallucinations"],
    }


def main():
    with open(GENERATED_REPLIES_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if OUTPUT_FILE.exists():
        existing = pd.read_csv(OUTPUT_FILE)
        completed = set(existing["id"].tolist())
        rows = existing.to_dict("records")
        print(f"Loaded {len(completed)} existing judgments.")
    else:
        completed = set()
        rows = []

    for item in tqdm(data):
        if item["id"] in completed:
            continue

        result = judge_reply(
            incoming_email=item["incoming_email"],
            generated_reply=item["generated_reply"],
            tone=item.get("tone", "Professional"),
        )

        if result is None:
            print(f"Judging failed for id={item['id']}, skipping.")
            continue

        rows.append(
            {
                "id": item["id"],
                "professionalism": result["professionalism"],
                "tone_match": result["tone_match"],
                "grammar": result["grammar"],
                "conciseness": result["conciseness"],
                "coverage_score": result["coverage_score"],
                "hallucination_score": result["hallucination_score"],
                "asks": json.dumps(result["asks"]),
                "hallucinations": json.dumps(result["hallucinations"]),
                "feedback": result["feedback"],
            }
        )

        pd.DataFrame(rows).to_csv(OUTPUT_FILE, index=False)
        time.sleep(SECONDS_PER_REQUEST)

    print(f"\nFinished! Judged replies: {len(rows)}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

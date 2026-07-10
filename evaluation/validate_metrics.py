"""Validates that the scoring system tracks real quality rather than being
an arbitrary formula.

This is explicitly an AUTOMATED PERTURBATION / SANITY-CHECK technique, NOT
human evaluation:

  - No human raters are involved anywhere in this pipeline.
  - The degraded variants below are synthetic constructions, not real
    low-quality replies collected from the wild.
  - The LLM-judge and the generator share the same model family (Gemini),
    which risks self-consistency bias -- the judge may systematically favor
    Gemini-style phrasing over, say, a different model's phrasing.

What this DOES demonstrate: the scorer behaves sensibly on constructed
adversarial cases (an off-topic, truncated, or generic non-answer reply
should score lower than the real ideal/generated reply, and it does).
What this does NOT demonstrate: agreement with human judgment. Report the
result as a pass/fail count, never as a fabricated "evaluator accuracy %".

Usage:
    python -m evaluation.validate_metrics
    python -m evaluation.validate_metrics --sample-size 10
"""

import argparse
import json
import random
import time

import pandas as pd
from scipy.stats import spearmanr

from evaluation.llm_judge import judge_reply
from evaluation.scoring import real_time_score
from generation.config import GENERATED_REPLIES_PATH, RESULTS_DIR, SECONDS_PER_REQUEST

FINAL_FILE = RESULTS_DIR / "final_scores.csv"
OUTPUT_FILE = RESULTS_DIR / "validation_report.json"

NON_ANSWER = "Thanks for reaching out. We'll get back to you soon."
WRONG_TONE = "Hey, whatever, we'll deal with it eventually, not really a big deal tbh."


def _truncate(text, fraction=0.25):
    words = text.split()
    cutoff = max(1, int(len(words) * fraction))
    return " ".join(words[:cutoff])


def _score_variant(incoming_email, reply_text, label):
    result = judge_reply(incoming_email, reply_text, tone="Professional")
    time.sleep(SECONDS_PER_REQUEST)

    if result is None:
        return None

    score = real_time_score(
        coverage_score=result["coverage_score"],
        hallucination_score=result["hallucination_score"],
        judge_scores=result,
        reply_text=reply_text,
        length="medium",
    )
    return {"label": label, "score": score}


def run_perturbation_suite(sample_size):
    with open(GENERATED_REPLIES_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    random.seed(42)
    sample = random.sample(data, min(sample_size, len(data)))

    checks = []
    failing_cases = []

    for i, item in enumerate(sample):
        # An off-topic reply is another sampled item's generated_reply
        off_topic_source = sample[(i + 1) % len(sample)]

        variants = {
            "ideal": item["ideal_reply"],
            "generated": item["generated_reply"],
            "off_topic": off_topic_source["generated_reply"],
            "truncated": _truncate(item["ideal_reply"]),
            "non_answer": NON_ANSWER,
            "wrong_tone": WRONG_TONE,
        }

        scored = {}
        for label, text in variants.items():
            result = _score_variant(item["incoming_email"], text, label)
            if result is None:
                continue
            scored[label] = result["score"]

        if "ideal" not in scored or "generated" not in scored:
            continue

        for degraded_label in ("off_topic", "truncated", "non_answer", "wrong_tone"):
            if degraded_label not in scored:
                continue

            passed = scored["ideal"] >= scored["generated"] > scored[degraded_label]
            checks.append(passed)

            if not passed:
                failing_cases.append(
                    {
                        "id": item["id"],
                        "comparison": f"ideal >= generated > {degraded_label}",
                        "scores": {
                            "ideal": scored["ideal"],
                            "generated": scored["generated"],
                            degraded_label: scored[degraded_label],
                        },
                    }
                )

    return {
        "sanity_checks_passed": sum(checks),
        "sanity_checks_total": len(checks),
        "failing_cases": failing_cases,
    }


def run_correlation_check():
    if not FINAL_FILE.exists():
        return None

    df = pd.read_csv(FINAL_FILE)
    corr, _ = spearmanr(df["coverage_score"], df["BERTScore"])
    return round(float(corr), 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=10)
    args = parser.parse_args()

    print(f"Running perturbation sanity suite on {args.sample_size} sampled items...")
    perturbation = run_perturbation_suite(args.sample_size)

    print("Computing coverage/BERTScore correlation cross-check...")
    correlation = run_correlation_check()

    report = {
        "method": "automated perturbation/sanity testing -- NOT human evaluation",
        "limitations": [
            "No human raters were involved in producing or validating any score.",
            "Degraded variants are synthetic constructions, not real low-quality replies.",
            "The judge and the generator share the same model family (Gemini), "
            "which risks self-consistency / shared-blind-spot bias.",
        ],
        **perturbation,
        "coverage_bertscore_spearman_correlation": correlation,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(
        f"\n{report['sanity_checks_passed']}/{report['sanity_checks_total']} "
        "sanity checks passed."
    )
    if failing := report["failing_cases"]:
        print(f"{len(failing)} failing case(s) -- see {OUTPUT_FILE}")
    print(f"Coverage/BERTScore Spearman correlation: {correlation}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

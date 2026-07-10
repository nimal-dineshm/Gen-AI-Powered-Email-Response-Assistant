"""Real-time, reference-free evaluation of a single reply -- used by both
POST /generate (bundled right after generation) and POST /evaluate
(standalone, for scoring an arbitrary externally-written reply). Shares the
same judge_reply() coverage+qualitative call as the offline batch pipeline,
but scores with real_time_score() since there's no ideal_reply reference to
compute BERTScore against for a brand-new email.
"""

from evaluation.llm_judge import judge_reply
from evaluation.scoring import rating, real_time_score


def evaluate_reply(incoming_email, reply, tone="Professional", length="medium", api_key=None):
    result = judge_reply(incoming_email, reply, tone=tone, api_key=api_key)

    if result is None:
        return {
            "success": False,
            "error": "Evaluation failed to return a parseable judgment.",
        }

    accuracy_score = real_time_score(
        coverage_score=result["coverage_score"],
        hallucination_score=result["hallucination_score"],
        judge_scores=result,
        reply_text=reply,
        length=length,
    )

    return {
        "success": True,
        "accuracy_score": accuracy_score,
        "tier": rating(accuracy_score),
        "sub_scores": {
            "coverage": result["coverage_score"],
            "professionalism": result["professionalism"],
            "tone_match": result["tone_match"],
            "grammar": result["grammar"],
            "conciseness": result["conciseness"],
            "hallucination_score": result["hallucination_score"],
        },
        "asks": result["asks"],
        "hallucinations": result["hallucinations"],
        "feedback": result["feedback"],
    }

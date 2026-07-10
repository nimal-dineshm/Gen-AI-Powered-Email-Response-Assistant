"""Shared scoring formulas for the accuracy/evaluation system.

Two variants, because the two situations have access to different signals:

- `real_time_score`: used by POST /evaluate for a brand-new email that has
  no reference "ideal" reply to compare against. Combines coverage (did it
  answer everything), an LLM-judge qualitative average, a hallucination
  penalty, and how well the reply's length matches the requested band.

- `offline_final_score`: used by the batch pipeline over the dataset, where
  every item DOES have a reference `ideal_reply`, so BERTScore against that
  reference is folded in as a genuine semantic-similarity signal. BERTScore
  can't be part of the real-time path because there's nothing to compare a
  live user's reply against.

The weights below are a deliberate design choice, not an empirically-tuned
optimum:

- Coverage gets the largest weight because it's the most legible, objective
  signal directly tied to "did this reply actually address the request" --
  the core of what "accurate" should mean for a reply.
- The qualitative judge average is weighted second because it's still
  LLM-based/softer than a structured yes/no coverage check.
- Hallucination gets a small weight because in practice it's a rare,
  near-binary penalty rather than a fine-grained differentiator across most
  replies -- but it must be present at all, since "don't invent facts" is an
  explicit requirement.
- BERTScore is offline-only (0.25) because it needs a reference reply and is
  best understood as a benchmarking/regression signal, not a real-time UX
  signal.

See evaluation/validate_metrics.py for the sanity checks that stand in for
"we didn't just make these weights up and never check them."
"""

WORD_BANDS = {
    "short": (40, 60),
    "medium": (80, 120),
    "long": (150, 200),
}

RATING_THRESHOLDS = [
    (90, "Excellent"),
    (80, "Very Good"),
    (70, "Good"),
    (60, "Fair"),
]


def rating(score):
    for threshold, label in RATING_THRESHOLDS:
        if score >= threshold:
            return label
    return "Needs Improvement"


def length_band_fit(reply_text, length):
    lo, hi = WORD_BANDS.get(length, WORD_BANDS["medium"])
    n_words = len(reply_text.split())

    if lo <= n_words <= hi:
        return 1.0

    distance = min(abs(n_words - lo), abs(n_words - hi))
    return max(0.0, 1 - distance / lo)


def judge_average(sub_scores):
    """Average of the 4 kept qualitative judge dimensions, each 1-10."""
    keys = ["professionalism", "tone_match", "grammar", "conciseness"]
    values = [sub_scores.get(k) for k in keys if sub_scores.get(k) is not None]
    if not values:
        return 0.0
    return sum(values) / len(values)


def real_time_score(coverage_score, hallucination_score, judge_scores, reply_text, length):
    judge_avg_norm = judge_average(judge_scores) / 10
    fit = length_band_fit(reply_text, length)

    score = (
        coverage_score * 0.40
        + judge_avg_norm * 0.35
        + hallucination_score * 0.15
        + fit * 0.10
    ) * 100

    return round(score, 2)


def offline_final_score(coverage_score, hallucination_score, judge_scores, bertscore_f1):
    judge_avg_norm = judge_average(judge_scores) / 10

    score = (
        coverage_score * 0.35
        + judge_avg_norm * 0.30
        + hallucination_score * 0.10
        + bertscore_f1 * 0.25
    ) * 100

    return round(score, 2)

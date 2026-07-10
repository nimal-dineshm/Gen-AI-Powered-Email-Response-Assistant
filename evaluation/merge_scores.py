"""Merge local (BERTScore) + judge (qualitative/coverage/hallucination)
scores into one per-response report, compute the weighted OfflineFinalScore,
and produce results/summary.json for the dashboard's Evaluation Report page.

Usage:
    python -m evaluation.merge_scores
"""

import json

import pandas as pd

from evaluation.scoring import offline_final_score, rating
from generation.config import DATASET_PATH, RESULTS_DIR

LOCAL_FILE = RESULTS_DIR / "local_scores.csv"
JUDGE_FILE = RESULTS_DIR / "judge_scores.csv"
FINAL_FILE = RESULTS_DIR / "final_scores.csv"
SUMMARY_FILE = RESULTS_DIR / "summary.json"
VALIDATION_FILE = RESULTS_DIR / "validation_report.json"


def main():
    if not LOCAL_FILE.exists():
        raise FileNotFoundError(f"{LOCAL_FILE} not found -- run evaluation.evaluate_local first.")
    if not JUDGE_FILE.exists():
        raise FileNotFoundError(f"{JUDGE_FILE} not found -- run evaluation.llm_judge first.")

    local = pd.read_csv(LOCAL_FILE)
    judge = pd.read_csv(JUDGE_FILE)

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = {item["id"]: item for item in json.load(f)}

    df = local.merge(judge, on="id", how="inner")
    df["tone"] = df["id"].map(lambda i: dataset.get(i, {}).get("tone", ""))
    df["difficulty"] = df["id"].map(lambda i: dataset.get(i, {}).get("difficulty", ""))
    df["subject"] = df["id"].map(lambda i: dataset.get(i, {}).get("subject", ""))

    df["FinalScore"] = df.apply(
        lambda row: offline_final_score(
            coverage_score=row["coverage_score"],
            hallucination_score=row["hallucination_score"],
            judge_scores={
                "professionalism": row["professionalism"],
                "tone_match": row["tone_match"],
                "grammar": row["grammar"],
                "conciseness": row["conciseness"],
            },
            bertscore_f1=row["BERTScore"],
        ),
        axis=1,
    )
    df["Rating"] = df["FinalScore"].apply(rating)

    df.to_csv(FINAL_FILE, index=False)

    print("\n========== Evaluation Summary ==========\n")
    print(f"Total Replies Evaluated : {len(df)}")
    print(f"Average BERTScore       : {df['BERTScore'].mean():.4f}")
    print(f"Average Coverage        : {df['coverage_score'].mean():.4f}")
    print(f"Average FinalScore      : {df['FinalScore'].mean():.2f}/100")
    print("\nRating Distribution\n")
    print(df["Rating"].value_counts())

    def breakdown(column):
        grouped = df.groupby(column)["FinalScore"].agg(["mean", "count"]).reset_index()
        grouped = grouped.rename(columns={column: "key", "mean": "mean_score"})
        grouped["mean_score"] = grouped["mean_score"].round(2)
        return grouped.sort_values("mean_score", ascending=False).to_dict("records")

    worst = df.sort_values("FinalScore").head(5)
    best = df.sort_values("FinalScore", ascending=False).head(5)

    def example_row(row):
        return {
            "id": int(row["id"]),
            "subject": row["subject"],
            "category": row["category"],
            "score": float(row["FinalScore"]),
            "rating": row["Rating"],
            "reason": row["feedback"],
        }

    validation = None
    if VALIDATION_FILE.exists():
        with open(VALIDATION_FILE, "r", encoding="utf-8") as f:
            validation = json.load(f)

    summary = {
        "n_items": len(df),
        "overall": {
            "mean": round(float(df["FinalScore"].mean()), 2),
            "median": round(float(df["FinalScore"].median()), 2),
            "stdev": round(float(df["FinalScore"].std()), 2),
        },
        "rating_distribution": df["Rating"].value_counts().to_dict(),
        "by_category": breakdown("category"),
        "by_tone": breakdown("tone"),
        "by_difficulty": breakdown("difficulty"),
        "worst_5": [example_row(r) for _, r in worst.iterrows()],
        "best_5": [example_row(r) for _, r in best.iterrows()],
        "scoring_weights": {
            "coverage": 0.35,
            "judge_qualitative_avg": 0.30,
            "hallucination": 0.10,
            "bertscore": 0.25,
        },
        "validation": validation,
    }

    with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nSaved merged report to: {FINAL_FILE}")
    print(f"Saved dashboard summary to: {SUMMARY_FILE}")


if __name__ == "__main__":
    main()

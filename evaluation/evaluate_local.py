"""Offline, reference-based diagnostics: BERTScore (semantic similarity to
the dataset's ideal_reply) plus ROUGE-L and length-ratio as secondary,
non-weighted diagnostic columns. BLEU has been dropped entirely -- it's an
n-gram precision metric built for translation, and it actively penalizes the
many legitimate ways to phrase an email reply. BERTScore is the one local
metric kept in the weighted OfflineFinalScore (see evaluation/scoring.py);
ROUGE-L and length ratio are reported for detail/debugging only.

Usage:
    python -m evaluation.evaluate_local
"""

import json

import pandas as pd
from bert_score import score as bert_score
from rouge_score import rouge_scorer
from tqdm import tqdm

from generation.config import GENERATED_REPLIES_PATH, RESULTS_DIR

OUTPUT_FILE = RESULTS_DIR / "local_scores.csv"


def main():
    with open(GENERATED_REPLIES_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Loaded {len(data)} replies.")

    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    references = [item["ideal_reply"] for item in data]
    candidates = [item["generated_reply"] for item in data]

    print("Computing BERTScore (this loads a transformer model, may take a moment)...")
    _, _, bert_f1 = bert_score(candidates, references, lang="en", verbose=False)

    results = []

    for item, bert_f1_value in tqdm(list(zip(data, bert_f1))):
        reference = item["ideal_reply"]
        generated = item["generated_reply"]

        rouge_l = rouge.score(reference, generated)["rougeL"].fmeasure

        ref_words = len(reference.split())
        gen_words = len(generated.split())
        length_ratio = 1 - abs(ref_words - gen_words) / max(ref_words, gen_words, 1)

        results.append(
            {
                "id": item["id"],
                "category": item["category"],
                "BERTScore": round(float(bert_f1_value), 4),
                "ROUGE_L_diagnostic": round(rouge_l, 4),
                "LengthRatio_diagnostic": round(length_ratio, 4),
            }
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_FILE, index=False)

    print(df.head())
    print("\n==========================")
    print(f"Average BERTScore          : {df.BERTScore.mean():.4f}")
    print(f"Average ROUGE-L (diag)     : {df.ROUGE_L_diagnostic.mean():.4f}")
    print(f"Average Length Ratio (diag): {df.LengthRatio_diagnostic.mean():.4f}")
    print("==========================")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

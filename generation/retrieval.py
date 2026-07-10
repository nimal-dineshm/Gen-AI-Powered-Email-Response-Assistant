"""Lightweight retrieval over the past-email dataset for few-shot grounding.

Uses TF-IDF + cosine similarity instead of embeddings. For a ~100-row corpus
of short business emails, category/tone overlap already gives strong lexical
signal, and TF-IDF is free, deterministic, and adds no network round trip or
extra API cost/latency per generation call. A larger, more topically diverse
corpus would likely benefit from swapping this for embedding-based retrieval
(Gemini's embedding API, or a local sentence-transformer) — see the README
for the full trade-off discussion.
"""

import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from generation.config import DATASET_PATH

# Below this similarity, the closest match is judged too weak to be useful
# style/structure guidance, and generation falls back to zero-shot rather
# than risk injecting a misleading example.
SIMILARITY_FLOOR = 0.05


class Retriever:
    def __init__(self, dataset_path=DATASET_PATH):
        with open(dataset_path, "r", encoding="utf-8") as f:
            self.rows = json.load(f)

        # Repeating category/tone tokens is a crude term-weighting trick to
        # bias cosine similarity toward same-category, same-tone matches
        # without needing a second model.
        corpus = [
            f"{row['incoming_email']} "
            f"{(row.get('category', '') + ' ') * 3}"
            f"{(row.get('tone', '') + ' ') * 2}"
            for row in self.rows
        ]

        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(corpus)

    def retrieve(self, email_text, k=3, exclude_id=None):
        query_vec = self.vectorizer.transform([email_text])
        similarities = cosine_similarity(query_vec, self.matrix)[0]

        ranked = sorted(
            range(len(self.rows)),
            key=lambda i: similarities[i],
            reverse=True,
        )

        results = []
        for i in ranked:
            row = self.rows[i]
            if exclude_id is not None and row.get("id") == exclude_id:
                continue
            if similarities[i] < SIMILARITY_FLOOR:
                break
            results.append(
                {
                    "id": row.get("id"),
                    "category": row.get("category"),
                    "tone": row.get("tone"),
                    "subject": row.get("subject"),
                    "incoming_email": row["incoming_email"],
                    "ideal_reply": row["ideal_reply"],
                    "similarity": round(float(similarities[i]), 4),
                }
            )
            if len(results) >= k:
                break

        return results


_retriever = None


def get_retriever():
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever

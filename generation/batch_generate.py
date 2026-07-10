"""Resumable CLI that generates a reply for every dataset item.

Usage:
    python -m generation.batch_generate
    python -m generation.batch_generate --limit 10
    python -m generation.batch_generate --no-resume
"""

import argparse
import json
import time

from tqdm import tqdm

from generation.config import (
    DATASET_PATH,
    GENERATED_REPLIES_PATH,
    SECONDS_PER_REQUEST,
)
from generation.generator import generate_reply


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="Max number of new replies to generate this run")
    parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    args = parser.parse_args()

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    GENERATED_REPLIES_PATH.parent.mkdir(parents=True, exist_ok=True)

    if args.resume and GENERATED_REPLIES_PATH.exists():
        with open(GENERATED_REPLIES_PATH, "r", encoding="utf-8") as f:
            generated = json.load(f)
        print(f"Loaded {len(generated)} existing replies.")
    else:
        generated = []

    completed_ids = {item["id"] for item in generated}
    n_new = 0

    for item in tqdm(dataset):
        if item["id"] in completed_ids:
            continue

        if args.limit is not None and n_new >= args.limit:
            break

        # Leave-one-out: never let an item retrieve its own ideal_reply as a
        # few-shot example, or its downstream eval score would be trivially
        # inflated by the model copying its own reference.
        result = generate_reply(
            email=item["incoming_email"],
            tone=item.get("tone", "Professional"),
            length=item.get("length", "medium"),
            additional_instruction=item.get("additional_instruction", ""),
            exclude_id=item["id"],
        )

        if not result["success"]:
            print(f"Reply {item['id']} failed: {result['error']}")
            if "quota" in result["error"].lower():
                print("\nGemini API quota exhausted. Stopping generation.")
                break
            continue

        generated.append(
            {
                "id": item["id"],
                "category": item["category"],
                "subject": item["subject"],
                "incoming_email": item["incoming_email"],
                "ideal_reply": item["ideal_reply"],
                "generated_reply": result["reply"],
                "tone": item["tone"],
                "grounded": result.get("grounded", False),
                "retrieved_example_ids": [
                    ex["id"] for ex in result.get("retrieved_examples", [])
                ],
            }
        )

        with open(GENERATED_REPLIES_PATH, "w", encoding="utf-8") as f:
            json.dump(generated, f, indent=4, ensure_ascii=False)

        n_new += 1
        time.sleep(SECONDS_PER_REQUEST)

    print(f"\nFinished! Generated replies: {len(generated)}")
    print(f"Saved to: {GENERATED_REPLIES_PATH}")


if __name__ == "__main__":
    main()

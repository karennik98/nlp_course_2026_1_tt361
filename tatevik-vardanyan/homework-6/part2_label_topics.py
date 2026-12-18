import os
import json
from gensim import corpora, models

MODELS_DIR = "models"
LABELS_PATH = os.path.join(MODELS_DIR, "topic_labels.json")


def main():
    try:
        lda = models.LdaModel.load(os.path.join(MODELS_DIR, "lda_model"))
        corpora.Dictionary.load(os.path.join(MODELS_DIR, "dictionary.dict"))
    except FileNotFoundError:
        raise SystemExit("Model not found. Run part1_train_lda.py first.")

    n = lda.num_topics

    # Show all topics (top 20 words with probabilities)
    print("=" * 70)
    for i in range(n):
        top = ", ".join(f"{w} ({p:.3f})" for w, p in lda.show_topic(i, topn=20))
        print(f"\nTopic {i}:\n{top}")
    print("=" * 70)

    # Ask for names; Enter = keep default
    labels = {}
    for i in range(n):
        default = f"Topic {i}"
        try:
            name = input(f"\nName for Topic {i} (Enter to skip): ").strip()
        except EOFError:
            name = ""
        labels[str(i)] = name if name else default

    # Save JSON
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=2)
    print(f"\nLabels saved to {LABELS_PATH}")

    # Final summary
    print("\nSummary:")
    for i in range(n):
        words = ", ".join(w for w, _ in lda.show_topic(i, topn=5))
        print(f"  Topic {i}: {labels[str(i)]}  [{words}]")


if __name__ == "__main__":
    main()

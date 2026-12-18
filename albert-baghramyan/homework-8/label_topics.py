import json
from pathlib import Path

import gensim
from gensim.models import LdaModel
from gensim.corpora import Dictionary

MODEL_DIR = Path(__file__).parent / "models"
MODEL_PATH = MODEL_DIR / "lda_model"
DICT_PATH = MODEL_DIR / "dictionary.gensim"
LABELS_PATH = MODEL_DIR / "topic_labels.json"


def main():
    print("Loading model and dictionary...")
    lda_model = LdaModel.load(str(MODEL_PATH))
    dictionary = Dictionary.load(str(DICT_PATH))

    print("\nTopics with top 20 words and probabilities:")
    print("=" * 80)
    default_labels = {}
    for idx in range(lda_model.num_topics):
        words = lda_model.show_topic(idx, topn=20)
        word_str = ", ".join([f"{word}({prob:.4f})" for word, prob in words])
        print(f"Topic {idx}: {word_str}")
        default_labels[str(idx)] = f"Topic {idx}"

    print("\n" + "=" * 80)
    print("Enter meaningful names for each topic (press Enter to keep default):")

    topic_labels = {}
    for idx in range(lda_model.num_topics):
        default = default_labels[str(idx)]
        user_input = input(f"Topic {idx} [{default}]: ").strip()
        topic_labels[str(idx)] = user_input if user_input else default

    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(topic_labels, f, indent=2)

    print("\nTopic labels saved to:", LABELS_PATH)
    print("\nFinal Topic Summary:")
    print("=" * 80)
    for idx in range(lda_model.num_topics):
        words = lda_model.show_topic(idx, topn=10)
        word_str = ", ".join([word for word, _ in words])
        print(f"{topic_labels[str(idx)]}: {word_str}")


if __name__ == "__main__":
    main()
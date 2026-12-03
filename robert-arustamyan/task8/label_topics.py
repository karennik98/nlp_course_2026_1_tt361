import json
from pathlib import Path

from gensim.corpora import Dictionary
from gensim.models import LdaModel

MODELS_DIR = Path(__file__).parent / "models"
MODEL_FILE = MODELS_DIR / "lda_model"
DICTIONARY_FILE = MODELS_DIR / "dictionary.dict"
LABELS_FILE = MODELS_DIR / "topic_labels.json"

TOP_WORDS = 20


def default_name(topic_id):
    return f"Topic {topic_id}"


def show_topic(model, topic_id):  # top 20 words with their probabilities
    print(f"\n=== Topic {topic_id} ===")
    for word, probability in model.show_topic(topic_id, topn=TOP_WORDS):
        print(f"{word:<15} {probability:.4f}")


def ask_labels(model):  # Enter keeps the default name
    labels = {}
    for topic_id in range(model.num_topics):
        show_topic(model, topic_id)
        name = input(f"Name for topic {topic_id} (Enter to skip): ").strip()
        labels[str(topic_id)] = name or default_name(topic_id)
    return labels


def print_summary(model, labels):
    print("\n=== Summary ===")
    for topic_id in range(model.num_topics):
        words = [word for word, _probability in model.show_topic(topic_id, topn=5)]
        print(f"Topic {topic_id}: {labels[str(topic_id)]} ({', '.join(words)})")


def main():
    model = LdaModel.load(str(MODEL_FILE))
    dictionary = Dictionary.load(str(DICTIONARY_FILE))
    print(f"Loaded model with {model.num_topics} topics, vocabulary of {len(dictionary)} words")

    labels = ask_labels(model)

    with open(LABELS_FILE, "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2)
    print(f"\nSaved topic labels to '{MODELS_DIR.name}/{LABELS_FILE.name}'")

    print_summary(model, labels)


if __name__ == "__main__":
    main()

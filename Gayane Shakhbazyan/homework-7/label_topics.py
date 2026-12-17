import json
import os
from gensim.corpora import Dictionary
from gensim.models import LdaModel


def main() -> None:
    model_path = os.path.join("models", "lda_model.gensim")
    dict_path = os.path.join("models", "dictionary.gensim")
    labels_path = os.path.join("models", "topic_labels.json")

    lda_model = LdaModel.load(model_path)
    Dictionary.load(dict_path)

    topic_labels: dict[str, str] = {}

    for topic_id in range(lda_model.num_topics):
        default_name = f"Topic {topic_id}"
        top_words = lda_model.show_topic(topic_id, topn=20)

        print(f"\n--- {default_name} (Top 20 Words) ---")
        for rank, (word, prob) in enumerate(top_words, start=1):
            print(f"  {rank:2d}. {word:<18} prob={prob:.4f}")

        user_input = input(
            f"Enter a name for {default_name} (or press Enter to keep '{default_name}'): "
        ).strip()

        topic_labels[str(topic_id)] = user_input if user_input else default_name

    os.makedirs(os.path.dirname(labels_path), exist_ok=True)
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(topic_labels, f, indent=2, ensure_ascii=False)

    print(f"\nSaved topic labels to '{labels_path}'.")
    print("\n=== Final Topic Summary ===")
    for topic_id in range(lda_model.num_topics):
        key = str(topic_id)
        top_5 = [w for w, _ in lda_model.show_topic(topic_id, topn=5)]
        print(f"  {key} -> {topic_labels[key]} | Top 5: {', '.join(top_5)}")


if __name__ == "__main__":
    main()

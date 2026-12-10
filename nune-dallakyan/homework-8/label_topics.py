import json
import os

from gensim.models import LdaModel
from gensim import corpora


print("Loading LDA model and dictionary...")

lda_model = LdaModel.load("models/lda_model")
dictionary = corpora.Dictionary.load("models/dictionary")

topic_labels = {}

print("\n========== TOPIC LABELING ==========\n")

for topic_id in range(lda_model.num_topics):

    print(f"\nTopic {topic_id}:")

    words = lda_model.show_topic(topic_id, topn=20)

    for word, probability in words:
        print(f"{word}: {probability:.4f}")

    label = input(
        f"\nEnter a name for Topic {topic_id} "
        f"(press Enter to skip): "
    ).strip()

    if label == "":
        label = f"Topic_{topic_id}"

    topic_labels[str(topic_id)] = label


os.makedirs("models", exist_ok=True)

with open("models/topic_labels.json", "w", encoding="utf-8") as file:
    json.dump(
        topic_labels,
        file,
        indent=4,
        ensure_ascii=False
    )


print("\n========== FINAL TOPIC LABELS ==========\n")

for topic_id, label in topic_labels.items():
    print(f"Topic {topic_id}: {label}")

print("\nTopic labels saved successfully!")
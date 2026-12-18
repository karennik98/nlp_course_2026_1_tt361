import json

from gensim.corpora import Dictionary
from gensim.models import LdaModel

from train_lda import MODELS


if __name__ == "__main__":
    dictionary = Dictionary.load(str(MODELS / "news.dict"))
    lda = LdaModel.load(str(MODELS / "news.lda"))
    labels = {}
    for topic in range(lda.num_topics):
        words = lda.get_topic_terms(topic, topn=20)
        print(
            topic,
            ", ".join(f"{dictionary[word_id]} ({probability:.4f})" for word_id, probability in words),
        )
        labels[str(topic)] = (
            input("Topic name [Enter for default]: ").strip() or f"Topic {topic}"
        )
    (MODELS / "labels.json").write_text(
        json.dumps(labels, indent=2), encoding="utf-8"
    )
    for topic, label in labels.items():
        print(topic, label)

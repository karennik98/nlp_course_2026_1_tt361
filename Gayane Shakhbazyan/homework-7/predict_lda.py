import json
import os
import re
from gensim.corpora import Dictionary
from gensim.models import LdaModel
from gensim.parsing.preprocessing import STOPWORDS


SAMPLE_DOCUMENTS = [
    (
        "Sample 1",
        "The new graphics card delivers amazing performance for gaming. "
        "The GPU can handle 4K resolution easily with ray tracing enabled. "
        "Gamers will love the improved frame rates.",
    ),
    (
        "Sample 2",
        "Scientists discovered a new exoplanet orbiting a distant star in the habitable zone. "
        "The research team published their findings in Nature journal. "
        "This discovery could provide insights into planetary formation.",
    ),
    (
        "Sample 3",
        "The basketball team won the championship after an incredible final game. "
        "The players celebrated with fans in the stadium. "
        "It was the team's first title in twenty years.",
    ),
    (
        "Sample 4",
        "Congress passed a new bill regarding healthcare reform. "
        "The president is expected to sign the legislation next week. "
        "The policy will affect millions of citizens across the country.",
    ),
    (
        "Sample 5",
        "I love cooking Italian food at home. "
        "Pasta carbonara and margherita pizza are my favorite dishes to make. "
        "Fresh ingredients make all the difference in authentic recipes.",
    ),
]


def preprocess_text(text: str) -> list[str]:
    tokens = re.findall(r"[a-z]+", text.lower())
    return [tok for tok in tokens if tok not in STOPWORDS and len(tok) >= 3]


def load_artifacts(
    model_path: str = os.path.join("models", "lda_model.gensim"),
    dict_path: str = os.path.join("models", "dictionary.gensim"),
    labels_path: str = os.path.join("models", "topic_labels.json"),
) -> tuple[LdaModel, Dictionary, dict[str, str]]:
    lda_model = LdaModel.load(model_path)
    dictionary = Dictionary.load(dict_path)

    if os.path.exists(labels_path):
        with open(labels_path, "r", encoding="utf-8") as f:
            labels = json.load(f)
    else:
        labels = {}

    for topic_id in range(lda_model.num_topics):
        key = str(topic_id)
        if key not in labels or not str(labels[key]).strip():
            labels[key] = f"Topic {topic_id}"

    return lda_model, dictionary, labels


def classify_document(
    text: str,
    lda_model: LdaModel,
    dictionary: Dictionary,
    labels: dict[str, str],
    top_k: int = 3,
) -> list[dict]:
    tokens = preprocess_text(text)
    bow = dictionary.doc2bow(tokens)
    doc_topics = lda_model.get_document_topics(bow, minimum_probability=0.0)

    sorted_topics = sorted(doc_topics, key=lambda item: item[1], reverse=True)[:top_k]

    results = []
    for topic_id, prob in sorted_topics:
        top_5_words = [word for word, _ in lda_model.show_topic(topic_id, topn=5)]
        results.append(
            {
                "topic_id": topic_id,
                "topic_name": labels.get(str(topic_id), f"Topic {topic_id}"),
                "probability": float(prob),
                "top_5_words": top_5_words,
            }
        )
    return results


def print_topic_summary(lda_model: LdaModel, labels: dict[str, str]) -> None:
    print("=== Loaded Topics Summary ===")
    for topic_id in range(lda_model.num_topics):
        key = str(topic_id)
        top_5 = [word for word, _ in lda_model.show_topic(topic_id, topn=5)]
        print(f"  [{topic_id}] {labels[key]} -> Top 5 words: {', '.join(top_5)}")
    print()


def main() -> None:
    lda_model, dictionary, labels = load_artifacts()
    print_topic_summary(lda_model, labels)

    print("=== Sample Document Classifications ===")
    for sample_title, doc_text in SAMPLE_DOCUMENTS:
        preview = doc_text if len(doc_text) <= 110 else doc_text[:107] + "..."
        print(f"\n{sample_title}")
        print(f"Preview: \"{preview}\"")

        top_3 = classify_document(doc_text, lda_model, dictionary, labels, top_k=3)
        for rank, item in enumerate(top_3, start=1):
            print(
                f"  {rank}. {item['topic_name']} "
                f"(prob: {item['probability']:.4f}) | "
                f"Top 5 words: {', '.join(item['top_5_words'])}"
            )


if __name__ == "__main__":
    main()

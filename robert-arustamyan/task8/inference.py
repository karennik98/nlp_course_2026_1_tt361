import json
from pathlib import Path

from gensim.corpora import Dictionary
from gensim.models import LdaModel

from train_lda import preprocess  # same preprocessing as in training

MODELS_DIR = Path(__file__).parent / "models"
MODEL_FILE = MODELS_DIR / "lda_model"
DICTIONARY_FILE = MODELS_DIR / "dictionary.dict"
LABELS_FILE = MODELS_DIR / "topic_labels.json"

TOP_TOPICS = 3
TOP_WORDS = 5
PREVIEW_LENGTH = 100

SAMPLE_DOCUMENTS = [  # sample documents from the assignment
    "The new graphics card delivers amazing performance for gaming. The GPU can handle "
    "4K resolution easily with ray tracing enabled. Gamers will love the improved frame rates.",
    "Scientists discovered a new exoplanet orbiting a distant star in the habitable zone. "
    "The research team published their findings in Nature journal. This discovery could "
    "provide insights into planetary formation.",
    "The basketball team won the championship after an incredible final game. The players "
    "celebrated with fans in the stadium. It was the team's first title in twenty years.",
    "Congress passed a new bill regarding healthcare reform. The president is expected to "
    "sign the legislation next week. The policy will affect millions of citizens across the country.",
    "I love cooking Italian food at home. Pasta carbonara and margherita pizza are my "
    "favorite dishes to make. Fresh ingredients make all the difference in authentic recipes.",
]


def load_labels(model):  # topics without a saved name keep the default one
    labels = {}
    if LABELS_FILE.exists():
        with open(LABELS_FILE, encoding="utf-8") as f:
            labels = json.load(f)
    return {topic_id: labels.get(str(topic_id), f"Topic {topic_id}") for topic_id in range(model.num_topics)}


def top_words(model, topic_id):
    return [word for word, _probability in model.show_topic(topic_id, topn=TOP_WORDS)]


def classify_document(text, model, dictionary):  # top 3 (topic id, probability) pairs
    bow = dictionary.doc2bow(preprocess(text))
    distribution = model.get_document_topics(bow, minimum_probability=0.0)
    return sorted(distribution, key=lambda topic: topic[1], reverse=True)[:TOP_TOPICS]


def print_all_topics(model, labels):
    print("=== Loaded topics ===")
    for topic_id in range(model.num_topics):
        print(f"Topic {topic_id}: {labels[topic_id]} ({', '.join(top_words(model, topic_id))})")
    print()


def print_classification(text, model, dictionary, labels):
    preview = text if len(text) <= PREVIEW_LENGTH else text[:PREVIEW_LENGTH] + "..."
    print(f"Document: {preview}")
    for rank, (topic_id, probability) in enumerate(classify_document(text, model, dictionary), start=1):
        print(f"  {rank}. {labels[topic_id]} (topic {topic_id}): {probability:.2%}")
        print(f"     Top words: {', '.join(top_words(model, topic_id))}")
    print()


def main():
    model = LdaModel.load(str(MODEL_FILE))
    dictionary = Dictionary.load(str(DICTIONARY_FILE))
    labels = load_labels(model)

    print_all_topics(model, labels)

    for number, text in enumerate(SAMPLE_DOCUMENTS, start=1):
        print(f"=== Sample {number} ===")
        print_classification(text, model, dictionary, labels)


if __name__ == "__main__":
    main()

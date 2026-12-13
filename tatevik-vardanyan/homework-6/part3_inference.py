import os
import json
from gensim import corpora, models
from gensim.parsing.preprocessing import STOPWORDS
from gensim.utils import simple_preprocess

MODELS_DIR = "models"

SAMPLES = [
    "The new graphics card delivers amazing performance for gaming. The GPU can handle 4K resolution easily with ray tracing enabled. Gamers will love the improved frame rates.",
    "Scientists discovered a new exoplanet orbiting a distant star in the habitable zone. The research team published their findings in Nature journal. This discovery could provide insights into planetary formation.",
    "The basketball team won the championship after an incredible final game. The players celebrated with fans in the stadium. It was the team's first title in twenty years.",
    "Congress passed a new bill regarding healthcare reform. The president is expected to sign the legislation next week. The policy will affect millions of citizens across the country.",
    "I love cooking Italian food at home. Pasta carbonara and margherita pizza are my favorite dishes to make. Fresh ingredients make all the difference in authentic recipes.",
]


def preprocess(text):
    # must be identical to training preprocessing
    tokens = simple_preprocess(text, deacc=True, min_len=3, max_len=50)
    return [t for t in tokens if t not in STOPWORDS]


def load_all():
    try:
        lda = models.LdaModel.load(os.path.join(MODELS_DIR, "lda_model"))
        dictionary = corpora.Dictionary.load(os.path.join(MODELS_DIR, "dictionary.dict"))
    except FileNotFoundError:
        raise SystemExit("Model not found. Run part1_train_lda.py first.")
    labels_path = os.path.join(MODELS_DIR, "topic_labels.json")
    if os.path.exists(labels_path):
        with open(labels_path, "r", encoding="utf-8") as f:
            labels = json.load(f)
    else:
        labels = {}
    labels = {str(i): labels.get(str(i), f"Topic {i}") for i in range(lda.num_topics)}
    return lda, dictionary, labels


def classify_document(text, lda, dictionary, top_n=3):
    bow = dictionary.doc2bow(preprocess(text))
    dist = lda.get_document_topics(bow, minimum_probability=0.0)
    dist = sorted(dist, key=lambda x: x[1], reverse=True)
    return dist[:top_n]


def show_result(text, lda, dictionary, labels):
    preview = text if len(text) <= 100 else text[:100] + "..."
    print("-" * 70)
    print(f"Document: {preview}")
    for topic_id, prob in classify_document(text, lda, dictionary):
        top5 = ", ".join(w for w, _ in lda.show_topic(topic_id, topn=5))
        print(f"  {labels[str(topic_id)]} (Topic {topic_id}): {prob:.1%}")
        print(f"      Top words: {top5}")


def main():
    lda, dictionary, labels = load_all()

    print("Loaded topics:")
    for i in range(lda.num_topics):
        words = ", ".join(w for w, _ in lda.show_topic(i, topn=5))
        print(f"  Topic {i}: {labels[str(i)]}  [{words}]")

    print("\nExample classifications")
    for s in SAMPLES:
        show_result(s, lda, dictionary, labels)


if __name__ == "__main__":
    main()

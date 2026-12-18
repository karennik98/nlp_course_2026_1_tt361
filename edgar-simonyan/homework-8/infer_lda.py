import json

from gensim.corpora import Dictionary
from gensim.models import LdaModel

from train_lda import MODELS, preprocess


def classify(text, dictionary, lda):
    bow = dictionary.doc2bow(preprocess(text))
    mixture = lda.get_document_topics(bow, minimum_probability=0)
    return sorted(mixture, key=lambda item: item[1], reverse=True)[:3]


SAMPLES = [
    "The new graphics card delivers amazing performance for gaming. The GPU can "
    "handle 4K resolution easily with ray tracing enabled. Gamers will love the "
    "improved frame rates.",
    "Scientists discovered a new exoplanet orbiting a distant star in the "
    "habitable zone. The research team published their findings in Nature "
    "journal. This discovery could provide insights into planetary formation.",
    "The basketball team won the championship after an incredible final game. "
    "The players celebrated with fans in the stadium. It was the team's first "
    "title in twenty years.",
    "Congress passed a new bill regarding healthcare reform. The president is "
    "expected to sign the legislation next week. The policy will affect "
    "millions of citizens across the country.",
    "I love cooking Italian food at home. Pasta carbonara and margherita pizza "
    "are my favorite dishes to make. Fresh ingredients make all the difference "
    "in authentic recipes.",
]


if __name__ == "__main__":
    dictionary = Dictionary.load(str(MODELS / "news.dict"))
    lda = LdaModel.load(str(MODELS / "news.lda"))
    labels = json.loads((MODELS / "labels.json").read_text(encoding="utf-8"))
    print("Loaded topics")
    for topic, name in labels.items():
        print(topic, name)
    for document in SAMPLES:
        print("\n", document[:90])
        for topic, probability in classify(document, dictionary, lda):
            words = ", ".join(word for word, _ in lda.show_topic(topic, topn=5))
            print(
                f"{topic} | {labels[str(topic)]} | {probability:.6f} | {words}"
            )

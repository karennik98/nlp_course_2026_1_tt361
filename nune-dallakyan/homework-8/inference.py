import json

from gensim.models import LdaModel
from gensim import corpora
from gensim.utils import simple_preprocess
from gensim.parsing.preprocessing import STOPWORDS


print("Loading model, dictionary and topic labels...")

lda_model = LdaModel.load("models/lda_model")
dictionary = corpora.Dictionary.load("models/dictionary")

with open("models/topic_labels.json", "r", encoding="utf-8") as file:
    topic_labels = json.load(file)


def preprocess_text(text):

    tokens = simple_preprocess(
        text,
        deacc=True,
        min_len=1
    )

    tokens = [
        word for word in tokens
        if word not in STOPWORDS and len(word) >= 3
    ]

    return tokens


print("\n========== LOADED TOPICS ==========\n")

for topic_id in range(lda_model.num_topics):

    label = topic_labels.get(
        str(topic_id),
        f"Topic_{topic_id}"
    )

    words = lda_model.show_topic(topic_id, topn=5)

    word_list = ", ".join([word for word, probability in words])

    print(f"{label}: {word_list}")


def classify_document(text):

    print("\n" + "=" * 70)
    print("DOCUMENT CLASSIFICATION")
    print("=" * 70)

    # Display document preview
    print("\nDocument preview:")
    print(text[:200] + ("..." if len(text) > 200 else ""))

    tokens = preprocess_text(text)

    bow = dictionary.doc2bow(tokens)

    if len(bow) == 0:
        print("\nNo known words found in the dictionary.")
        return

    topic_distribution = lda_model.get_document_topics(
        bow,
        minimum_probability=0
    )

    top_topics = sorted(
        topic_distribution,
        key=lambda item: item[1],
        reverse=True
    )[:3]

    print("\nTop 3 Topics:\n")

    for rank, (topic_id, probability) in enumerate(
        top_topics,
        start=1
    ):

        label = topic_labels.get(
            str(topic_id),
            f"Topic_{topic_id}"
        )

        print(f"{rank}. {label} — {probability * 100:.2f}%")

        words = lda_model.show_topic(
            topic_id,
            topn=5
        )

        word_list = ", ".join(
            [word for word, prob in words]
        )

        print(f"   Top words: {word_list}")


sample_documents = [

    """
    The new graphics card delivers amazing performance for gaming.
    The GPU can handle 4K resolution easily with ray tracing enabled.
    Gamers will love the improved frame rates.
    """,

    """
    Scientists discovered a new exoplanet orbiting a distant star
    in the habitable zone. The research team published their findings
    in Nature journal. This discovery could provide insights into
    planetary formation.
    """,

    """
    The basketball team won the championship after an incredible
    final game. The players celebrated with fans in the stadium.
    It was the team's first title in twenty years.
    """,

    """
    Congress passed a new bill regarding healthcare reform.
    The president is expected to sign the legislation next week.
    The policy will affect millions of citizens across the country.
    """,

    """
    I love cooking Italian food at home. Pasta carbonara and
    margherita pizza are my favorite dishes to make.
    Fresh ingredients make all the difference in authentic recipes.
    """
]

print("\n\n========== SAMPLE DOCUMENT TESTING ==========")

for index, document in enumerate(sample_documents, start=1):

    print(f"\n\nSAMPLE {index}")

    classify_document(document)


print("\n\nAll sample documents have been classified!")
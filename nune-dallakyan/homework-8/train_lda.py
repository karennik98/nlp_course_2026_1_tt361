import os
import re

from sklearn.datasets import fetch_20newsgroups
from gensim import corpora
from gensim.models import LdaModel
from gensim.utils import simple_preprocess
from gensim.parsing.preprocessing import STOPWORDS


print("Loading 20 Newsgroups dataset...")

dataset = fetch_20newsgroups(
    subset="train",
    remove=("headers", "footers", "quotes")
)

documents = dataset.data[:1000]

print(f"Loaded {len(documents)} documents.")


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


print("Preprocessing documents...")

processed_docs = [
    preprocess_text(doc) for doc in documents
]


print("Creating dictionary...")

dictionary = corpora.Dictionary(processed_docs)

dictionary.filter_extremes(
    no_below=5,
    no_above=0.5
)

print(f"Dictionary size: {len(dictionary)}")


print("Creating Bag of Words corpus...")

corpus = [
    dictionary.doc2bow(doc)
    for doc in processed_docs
]

corpus = [doc for doc in corpus if len(doc) > 0]

print(f"Documents in corpus: {len(corpus)}")


print("\nTraining LDA model...")

lda_model = LdaModel(
    corpus=corpus,
    id2word=dictionary,
    num_topics=10,
    passes=15,
    alpha="auto",
    eta="auto",
    random_state=42
)

print("Model training completed!")


os.makedirs("models", exist_ok=True)

lda_model.save("models/lda_model")
dictionary.save("models/dictionary")

print("\nModel and dictionary saved successfully!")


print("\n========== DISCOVERED TOPICS ==========\n")

for topic_id, topic_words in lda_model.print_topics(
    num_topics=10,
    num_words=15
):
    print(f"Topic {topic_id}:")
    print(topic_words)
    print("-" * 70)
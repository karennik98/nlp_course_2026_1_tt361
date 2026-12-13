import os
from sklearn.datasets import fetch_20newsgroups
from gensim import corpora, models
from gensim.parsing.preprocessing import STOPWORDS
from gensim.utils import simple_preprocess

NUM_TOPICS = 10
PASSES = 15
MODELS_DIR = "models"


def preprocess(text):
    # tokenize + lowercase + remove punctuation, words >= 3 chars
    tokens = simple_preprocess(text, deacc=True, min_len=3, max_len=50)
    # remove gensim stopwords
    return [t for t in tokens if t not in STOPWORDS]


def main():
    # 1. Load first 1000 training documents (no headers/footers/quotes)
    data = fetch_20newsgroups(subset="train",
                              remove=("headers", "footers", "quotes"))
    texts = data.data[:1000]
    print(f"Loaded documents: {len(texts)}")

    # 2. Preprocessing
    docs = [preprocess(t) for t in texts]

    # 3. Dictionary + filtering (rare: <5 docs, common: >50% of docs)
    dictionary = corpora.Dictionary(docs)
    dictionary.filter_extremes(no_below=5, no_above=0.5)
    print(f"Vocabulary size: {len(dictionary)}")

    # 4. Bag-of-Words
    corpus = [dictionary.doc2bow(d) for d in docs]

    # 5. Train LDA
    lda = models.LdaModel(corpus=corpus,
                          id2word=dictionary,
                          num_topics=NUM_TOPICS,
                          passes=PASSES,
                          alpha="auto",
                          eta="auto",
                          random_state=42)

    # 6. Save
    os.makedirs(MODELS_DIR, exist_ok=True)
    lda.save(os.path.join(MODELS_DIR, "lda_model"))
    dictionary.save(os.path.join(MODELS_DIR, "dictionary.dict"))
    print(f"Model and dictionary saved to '{MODELS_DIR}/'")

    # 7. Print topics (top 15 words)
    print("\nDiscovered topics:")
    for i in range(NUM_TOPICS):
        words = [w for w, _ in lda.show_topic(i, topn=15)]
        print(f"Topic {i}: {', '.join(words)}")


if __name__ == "__main__":
    main()

import json
import re
from pathlib import Path

import gensim
import gensim.corpora as corpora
from gensim.models import LdaModel
from gensim.parsing.preprocessing import STOPWORDS
from sklearn.datasets import fetch_20newsgroups

MODEL_DIR = Path(__file__).parent / "models"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "lda_model"
DICT_PATH = MODEL_DIR / "dictionary.gensim"


def remove_headers_footers_quotes(text):
    lines = text.split("\n")
    cleaned_lines = []
    in_headers = True
    for line in lines:
        if in_headers and line.strip() == "":
            in_headers = False
            continue
        if in_headers:
            continue
        if line.startswith(">") or line.startswith("|"):
            continue
        if re.match(r"^In article <.*>", line):
            continue
        if re.match(r"^.*writes:", line):
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def preprocess(text):
    text = remove_headers_footers_quotes(text)
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [t for t in tokens if len(t) >= 3 and t not in STOPWORDS]
    return tokens


def main():
    print("Loading 20 Newsgroups dataset...")
    newsgroups = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"))
    documents = newsgroups.data[:1000]
    print(f"Loaded {len(documents)} documents")

    print("Preprocessing documents...")
    processed_docs = [preprocess(doc) for doc in documents]

    print("Building dictionary...")
    dictionary = corpora.Dictionary(processed_docs)
    dictionary.filter_extremes(no_below=5, no_above=0.5)
    print(f"Dictionary size: {len(dictionary)}")

    print("Creating corpus...")
    corpus = [dictionary.doc2bow(doc) for doc in processed_docs]

    print("Training LDA model...")
    lda_model = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=10,
        passes=15,
        alpha="auto",
        eta="auto",
        random_state=42,
        eval_every=None
    )

    print("Saving model and dictionary...")
    lda_model.save(str(MODEL_PATH))
    dictionary.save(str(DICT_PATH))

    print("\nTop 15 words per topic:")
    for idx in range(10):
        words = lda_model.show_topic(idx, topn=15)
        word_str = ", ".join([f"{word}({prob:.4f})" for word, prob in words])
        print(f"Topic {idx}: {word_str}")


if __name__ == "__main__":
    main()
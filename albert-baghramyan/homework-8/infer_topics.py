import json
import re
from pathlib import Path

import gensim
from gensim.models import LdaModel
from gensim.corpora import Dictionary
from gensim.parsing.preprocessing import STOPWORDS

MODEL_DIR = Path(__file__).parent / "models"
MODEL_PATH = MODEL_DIR / "lda_model"
DICT_PATH = MODEL_DIR / "dictionary.gensim"
LABELS_PATH = MODEL_DIR / "topic_labels.json"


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
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [t for t in tokens if len(t) >= 3 and t not in STOPWORDS]
    return tokens


def main():
    print("Loading model, dictionary, and topic labels...")
    lda_model = LdaModel.load(str(MODEL_PATH))
    dictionary = Dictionary.load(str(DICT_PATH))
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        topic_labels = json.load(f)

    sample_docs = [
        "The space shuttle launch was delayed due to technical issues with the main engines. NASA engineers are working to resolve the problem before the next launch window.",
        "The baseball team won the championship after a thrilling final game. The pitcher threw a complete game shutout and was named MVP of the series.",
        "Microsoft released a new version of Windows with improved security features and a redesigned user interface. The update includes better support for touch screens.",
        "The patient was diagnosed with a rare form of cancer and will undergo chemotherapy treatment. Doctors are optimistic about the prognosis.",
        "The stock market reached an all-time high today as technology stocks surged. Investors are optimistic about the economic recovery."
    ]

    print("\n" + "=" * 80)
    print("TOPIC INFERENCE RESULTS")
    print("=" * 80)

    for i, doc in enumerate(sample_docs, 1):
        print(f"\nDocument {i}:")
        print(f"Preview: {doc[:150]}...")

        tokens = preprocess(doc)
        bow = dictionary.doc2bow(tokens)
        topic_probs = lda_model.get_document_topics(bow, minimum_probability=0)

        top_topics = sorted(topic_probs, key=lambda x: x[1], reverse=True)[:3]

        print(f"\nTop 3 topics:")
        for topic_id, prob in top_topics:
            label = topic_labels.get(str(topic_id), f"Topic {topic_id}")
            words = lda_model.show_topic(topic_id, topn=5)
            word_str = ", ".join([f"{word}({p:.4f})" for word, p in words])
            print(f"  {label} (prob={prob:.4f}): {word_str}")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
import os
import re
from sklearn.datasets import fetch_20newsgroups
from gensim.corpora import Dictionary
from gensim.models import LdaModel
from gensim.parsing.preprocessing import STOPWORDS


def preprocess_text(text: str) -> list[str]:
    tokens = re.findall(r"[a-z]+", text.lower())    # nsim-ի stopword-երը և պահում >= 3 տառ ունեցող բառերը
    return [tok for tok in tokens if tok not in STOPWORDS and len(tok) >= 3]


def main() -> None:
    print("Loading first 1000 documents from 20 Newsgroups (train)...")
    dataset = fetch_20newsgroups(
        subset="train",
        remove=("headers", "footers", "quotes"),
    )
    docs = dataset.data[:1000]

    processed_docs = [preprocess_text(doc) for doc in docs]

    dictionary = Dictionary(processed_docs)
    # Ֆիլտրում ենք՝ հանդիպած < 5 փաստաթղթում և > 50% փաստաթղթերում
    dictionary.filter_extremes(no_below=5, no_above=0.5)

    corpus = [dictionary.doc2bow(doc) for doc in processed_docs]

    print("Training LDA model (10 topics, 15 passes, auto alpha & eta)...")
    lda_model = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=10,
        passes=15,
        alpha="auto",
        eta="auto",
        random_state=42,
    )

    os.makedirs("models", exist_ok=True)
    model_path = os.path.join("models", "lda_model.gensim")
    dict_path = os.path.join("models", "dictionary.gensim")

    lda_model.save(model_path)
    dictionary.save(dict_path)
    print(f"Saved LDA model to '{model_path}' and dictionary to '{dict_path}'.\n")

    print("=== Discovered Topics (Top 15 Words) ===")
    for topic_id in range(lda_model.num_topics):
        top_words = lda_model.show_topic(topic_id, topn=15)
        formatted = ", ".join([f"{word} ({prob:.3f})" for word, prob in top_words])
        print(f"Topic {topic_id}: {formatted}")


if __name__ == "__main__":
    main()

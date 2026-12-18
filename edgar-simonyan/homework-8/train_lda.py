from pathlib import Path

from gensim.corpora import Dictionary
from gensim.models import LdaModel
from gensim.parsing.preprocessing import STOPWORDS
from gensim.utils import tokenize
from sklearn.datasets import fetch_20newsgroups


MODELS = Path("models")


def preprocess(text):
    return [
        word
        for word in tokenize(text, lowercase=True)
        if len(word) >= 3 and word not in STOPWORDS
    ]


if __name__ == "__main__":
    data = fetch_20newsgroups(
        subset="train",
        shuffle=True,
        random_state=42,
        remove=("headers", "footers", "quotes"),
    )
    texts = [preprocess(document) for document in data.data[:1000]]
    dictionary = Dictionary(texts)
    dictionary.filter_extremes(no_below=5, no_above=0.5, keep_n=None)
    corpus = [dictionary.doc2bow(tokens) for tokens in texts]
    lda = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=10,
        passes=15,
        alpha="auto",
        eta="auto",
        random_state=42,
    )
    MODELS.mkdir(exist_ok=True)
    lda.save(str(MODELS / "news.lda"))
    dictionary.save(str(MODELS / "news.dict"))
    print(
        "Documents, nonempty, vocabulary:",
        len(corpus),
        sum(bool(document) for document in corpus),
        len(dictionary),
    )
    for topic in range(lda.num_topics):
        print(topic, ", ".join(word for word, _ in lda.show_topic(topic, 15)))

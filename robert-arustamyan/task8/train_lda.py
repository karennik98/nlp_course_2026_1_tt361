from pathlib import Path

from gensim.corpora import Dictionary
from gensim.models import LdaModel
from gensim.parsing.preprocessing import STOPWORDS
from gensim.utils import simple_preprocess
from sklearn.datasets import fetch_20newsgroups

MODELS_DIR = Path(__file__).parent / "models"
MODEL_FILE = MODELS_DIR / "lda_model"
DICTIONARY_FILE = MODELS_DIR / "dictionary.dict"

NUM_DOCUMENTS = 1000  # first 1000 documents of the training subset
NUM_TOPICS = 10
PASSES = 15
MIN_WORD_LENGTH = 3
NO_BELOW = 5  # drop words that appear in fewer than 5 documents
NO_ABOVE = 0.5  # drop words that appear in more than 50% of documents
RANDOM_STATE = 42  # same topics on every run
TOP_WORDS = 15


def load_documents():  # 20 Newsgroups without headers, footers and quotes
    dataset = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"))
    return dataset.data[:NUM_DOCUMENTS]


def preprocess(text):  # tokenize + lowercase, keep words of 3+ chars, drop stopwords
    tokens = simple_preprocess(text, min_len=MIN_WORD_LENGTH)
    return [token for token in tokens if token not in STOPWORDS]


def build_dictionary(documents):  # word <-> id mapping without very rare / very common words
    dictionary = Dictionary(documents)
    dictionary.filter_extremes(no_below=NO_BELOW, no_above=NO_ABOVE)
    return dictionary


def train(corpus, dictionary):  # alpha and eta are learned from the data
    return LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=NUM_TOPICS,
        passes=PASSES,
        alpha="auto",
        eta="auto",
        random_state=RANDOM_STATE,
    )


def print_topics(model):
    for topic_id in range(model.num_topics):
        words = [word for word, _probability in model.show_topic(topic_id, topn=TOP_WORDS)]
        print(f"Topic {topic_id}: {', '.join(words)}")


def main():
    print("Loading 20 Newsgroups dataset...")
    raw_documents = load_documents()
    print(f"Documents: {len(raw_documents)}")

    documents = [preprocess(text) for text in raw_documents]
    dictionary = build_dictionary(documents)
    corpus = [dictionary.doc2bow(document) for document in documents]  # Bag-of-Words
    print(f"Vocabulary size after filtering: {len(dictionary)}")

    print(f"Training LDA model ({NUM_TOPICS} topics, {PASSES} passes)...")
    model = train(corpus, dictionary)

    MODELS_DIR.mkdir(exist_ok=True)
    model.save(str(MODEL_FILE))
    dictionary.save(str(DICTIONARY_FILE))
    print(f"Saved model and dictionary to '{MODELS_DIR.name}/'\n")

    print(f"=== Discovered topics (top {TOP_WORDS} words) ===")
    print_topics(model)


if __name__ == "__main__":
    main()

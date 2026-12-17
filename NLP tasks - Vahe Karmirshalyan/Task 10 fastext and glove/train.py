"""
train.py - trains the 3 embedding models on the same data with the same main settings:
    1. Word2Vec  (Gensim)       - learns one vector per word by predicting neighbours
    2. FastText  (Gensim)       - the same, but a word vector is the sum of its character n-grams
    3. GloVe     (glove.py)     - learns vectors from the global co-occurrence counts

Input:  data/sentences.txt   (made by prepare_data.py)
Output: models/word2vec.model, models/fasttext.model, models/glove.kv (10 epochs), models/glove_30.kv (30 epochs)

Run from the task folder:
    python train.py
"""

import time
from pathlib import Path

from gensim.models import FastText, KeyedVectors, Word2Vec
from gensim.models.word2vec import LineSentence

import glove

TASK_DIR = Path(__file__).parent
SENTENCES_FILE = TASK_DIR / "data" / "sentences.txt"
MODELS_DIR = TASK_DIR / "models"

# settings shared by all 3 models (from the task)
VECTOR_SIZE = 100
WINDOW = 5
EPOCHS = 10
MIN_COUNT = 1
SEED = 42

GENSIM_PARAMS = {
    "vector_size": VECTOR_SIZE,
    "window": WINDOW,
    "epochs": EPOCHS,
    "min_count": MIN_COUNT,
    "seed": SEED,
    "sg": 1,              # skip-gram: works better than CBOW for rare words
    "negative": 5,        # negative sampling with 5 "wrong" words per real pair
    "workers": 8,         # CPU threads
}
FASTTEXT_NGRAMS = {"min_n": 3, "max_n": 6}    # character n-grams of 3 to 6 letters (Gensim default)
GLOVE_LEARNING_RATE = 0.05
GLOVE_EXTRA_EPOCHS = 30     # a second GloVe model: 10 epochs are too few for GloVe on a small corpus


def train_word2vec(sentences):
    model = Word2Vec(sentences, **GENSIM_PARAMS)
    model.save(str(MODELS_DIR / "word2vec.model"))
    return model.wv


def train_fasttext(sentences):
    model = FastText(sentences, **GENSIM_PARAMS, **FASTTEXT_NGRAMS)
    model.save(str(MODELS_DIR / "fasttext.model"))
    return model.wv


def train_glove(sentences, epochs, file_name):
    """Builds the co-occurrence matrix, trains GloVe and saves it as Gensim KeyedVectors (same API as the others)."""
    words, word_to_id = glove.build_vocab(sentences, MIN_COUNT)
    cooc = glove.build_cooccurrence(sentences, word_to_id, WINDOW)
    print(f"  co-occurrence matrix: {len(words):,} x {len(words):,}, {cooc.nnz:,} non-zero pairs")
    vectors = glove.train_glove(cooc, VECTOR_SIZE, epochs, GLOVE_LEARNING_RATE, SEED)

    wv = KeyedVectors(VECTOR_SIZE)
    wv.add_vectors(words, vectors)
    wv.save(str(MODELS_DIR / file_name))
    return wv


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    sentences = list(LineSentence(str(SENTENCES_FILE)))
    print(f"sentences: {len(sentences):,}")

    models = [("Word2Vec", train_word2vec),
              ("FastText", train_fasttext),
              (f"GloVe {EPOCHS} epochs", lambda s: train_glove(s, EPOCHS, "glove.kv")),
              (f"GloVe {GLOVE_EXTRA_EPOCHS} epochs", lambda s: train_glove(s, GLOVE_EXTRA_EPOCHS, f"glove_{GLOVE_EXTRA_EPOCHS}.kv"))]
    for name, train in models:
        print(f"\ntraining {name} ...")
        start = time.time()
        wv = train(sentences)
        print(f"{name}: {len(wv):,} words x {wv.vector_size} dims, {(time.time() - start) / 60:.1f} min")

    print("\nsaved to:", MODELS_DIR)


if __name__ == "__main__":
    main()

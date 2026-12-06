"""
train.py - trains a Word2Vec skip-gram model on the cleaned sentences.

Input:  data/processed/sentences.txt   (made by preprocess.py, one sentence per line)
Output: models/word2vec.model

Run from the task folder:
    python train.py
"""

import logging
import time
from pathlib import Path

from gensim.models import Word2Vec
from gensim.models.word2vec import LineSentence

SENTENCES_FILE = Path(__file__).parent / "data" / "processed" / "sentences.txt"
MODEL_FILE = Path(__file__).parent / "models" / "word2vec.model"

PARAMS = {
    "sg": 1,              # skip-gram: predict the neighbours from the centre word
    "hs": 0,              # no hierarchical softmax ...
    "negative": 15,       # ... negative sampling with 15 "wrong" words per real pair instead
    "vector_size": 300,   # length of every word vector
    "window": 5,          # up to 5 words on each side are neighbours
    "min_count": 5,       # ignore words seen fewer than 5 times
    "sample": 1e-3,       # randomly skip very frequent words (է, և, ...)
    "epochs": 20,         # passes over the whole corpus
    "seed": 42,           # fixed random start
    "workers": 8,         # CPU threads (gensim does not use the GPU)
}


def main():
    logging.basicConfig(format="%(asctime)s %(message)s", level=logging.INFO)

    sentences = LineSentence(str(SENTENCES_FILE))   # reads the file line by line, split into words

    start = time.time()
    model = Word2Vec(sentences, **PARAMS)            # builds the vocabulary, then trains
    minutes = (time.time() - start) / 60

    MODEL_FILE.parent.mkdir(exist_ok=True)
    model.save(str(MODEL_FILE))

    print("training time:", round(minutes, 1), "minutes")
    print("vocabulary size:", len(model.wv))
    print("vector shape:", model.wv.vectors.shape)
    print("saved to:", MODEL_FILE)


if __name__ == "__main__":
    main()

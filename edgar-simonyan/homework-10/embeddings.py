import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from gensim.models import FastText, KeyedVectors, Word2Vec
from glove import Corpus, Glove
from nltk.corpus import brown


GROUPS = [
    [
        "The teacher teaches algebra in the classroom.",
        "Teachers teach by giving examples.",
    ],
    [
        "Teaching requires patience and practice.",
        "An unteachable pupil refused every lesson.",
    ],
    [
        "The computer computed the answer.",
        "Engineers compute the cost of each design.",
    ],
    [
        "The computation took several hours.",
        "A computational error required recomputation.",
    ],
    [
        "The natural sound faded naturally.",
        "The unnaturalness of the imitation surprised us.",
    ],
    [
        "A quick runner finished quickly.",
        "The quick response helped the teacher.",
    ],
]


def clean(words):
    return re.findall(r"[a-z]+", " ".join(words).lower())


if __name__ == "__main__":
    base = [clean(sentence) for sentence in brown.sents()]
    sentences = base + [clean([sentence]) for group in GROUPS for sentence in group]
    counts = Counter(word for sentence in sentences for word in sentence)
    output = Path("models")
    output.mkdir(exist_ok=True)
    common = {
        "sentences": sentences,
        "vector_size": 100,
        "window": 5,
        "epochs": 10,
        "min_count": 1,
        "sg": 1,
        "negative": 5,
        "seed": 42,
        "workers": 1,
    }
    word2vec = Word2Vec(**common).wv
    fasttext = FastText(**common, min_n=3, max_n=6, bucket=150000).wv

    corpus = Corpus()
    corpus.fit(sentences, window=5)
    glove = Glove(no_components=100, learning_rate=0.05, random_state=42)
    glove.fit(corpus.matrix, epochs=10, no_threads=1)
    glove.add_dictionary(corpus.dictionary)
    words = sorted(glove.dictionary, key=glove.dictionary.get)
    glove_vectors = KeyedVectors(100, dtype=np.float64)
    glove_vectors.add_vectors(words, glove.word_vectors)
    glove_vectors.save(str(output / "brown_glove.kv"))
    glove_vectors = KeyedVectors.load(str(output / "brown_glove.kv"))

    out_of_vocabulary = (
        "teachable unteacher supercomputer miscomputation unnaturally".split()
    )
    pairs = [
        ("unteachable", "teacher"),
        ("recomputation", "computation"),
        ("unnaturalness", "natural"),
    ]
    analogies = [
        ("teacher", "teaching", "computer"),
        ("natural", "naturally", "quick"),
    ]

    def available(vectors, word):
        try:
            return bool(np.linalg.norm(vectors[word]) > 0)
        except KeyError:
            return False

    results = {}
    for name, vectors in [
        ("Word2Vec", word2vec),
        ("FastText", fasttext),
        ("GloVe", glove_vectors),
    ]:
        results[name] = {
            "access": [available(vectors, word) for word in out_of_vocabulary],
            "rare": [float(vectors.similarity(first, second)) for first, second in pairs],
            "neighbors": {
                word: vectors.most_similar(word, topn=5)
                for word in ["teaching", "computation"]
            },
            "analogies": [
                vectors.most_similar(positive=[second, third], negative=[first], topn=3)
                for first, second, third in analogies
            ],
        }
    checked = sorted(
        set(out_of_vocabulary) | {word for pair in pairs for word in pair}
    )
    print(
        json.dumps(
            {
                "sentences": len(base),
                "tokens": counts.total(),
                "vocab": len(counts),
                "groups": GROUPS,
                "counts": {word: counts[word] for word in checked},
                "results": results,
            },
            indent=2,
        )
    )

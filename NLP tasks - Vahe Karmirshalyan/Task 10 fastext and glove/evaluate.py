"""
evaluate.py - runs the 4 experiments of the task on every model and compares them:
    1. OOV words: can the model give a vector for a word it never saw?
    2. Rare words: cosine similarity of a rare word and its common relative
    3. Morphology: the 5 nearest neighbours of "teaching" and "computation"
    4. Analogies: a : b = c : ?  answered with the word closest to b - a + c

Input:  models/ (made by train.py), data/sentences.txt (for word counts)
Output: results/evaluation.txt (the same text is printed)

Run from the task folder:
    python evaluate.py
"""

from collections import Counter
from pathlib import Path

from gensim.models import FastText, KeyedVectors, Word2Vec

TASK_DIR = Path(__file__).parent
MODELS_DIR = TASK_DIR / "models"
SENTENCES_FILE = TASK_DIR / "data" / "sentences.txt"
RESULT_FILE = TASK_DIR / "results" / "evaluation.txt"

TOP_N = 5           # neighbours shown in experiment 3, answers shown in experiment 4
COL = 13            # width of a model column in the tables

# Experiment 1: OOV word -> a seen relative, to check if FastText's vector for the OOV word makes sense
OOV_WORDS = {"teachable": "teach", "unteacher": "teacher", "supercomputer": "computer",
             "miscomputation": "computation", "unnaturally": "natural"}
RARE_PAIRS = [("unteachable", "teacher"), ("recomputation", "computation"), ("unnaturalness", "natural")]
NEIGHBOUR_WORDS = ["teaching", "computation"]
ANALOGIES = [("teacher", "teaching", "computer", "computing"),      # a : b = c : expected
             ("natural", "naturally", "quick", "quickly")]


def load_models():
    """All models as word-vector objects with the same API (similarity, most_similar)."""
    return {"Word2Vec": Word2Vec.load(str(MODELS_DIR / "word2vec.model")).wv,
            "FastText": FastText.load(str(MODELS_DIR / "fasttext.model")).wv,
            "GloVe-10": KeyedVectors.load(str(MODELS_DIR / "glove.kv")),
            "GloVe-30": KeyedVectors.load(str(MODELS_DIR / "glove_30.kv"))}


def in_vocab(wv, word):
    """True if the word itself was learned. For FastText `word in wv` is also true for unseen words, so the vocabulary is checked."""
    return word in wv.key_to_index


def experiment_1(models, counts):
    """OOV: for every word, does each model have a vector, and from where."""
    lines = ["EXPERIMENT 1: OOV WORDS", "",
             "in vocab = the word was in the training data, n-grams = vector built from character n-grams, - = no vector", "",
             f"{'word':<16}{'count':>6}" + "".join(f"{name:>{COL}}" for name in models)]
    for word in OOV_WORDS:
        cells = []
        for wv in models.values():
            if in_vocab(wv, word):
                cells.append("in vocab")
            elif word in wv:                        # only FastText gets here
                cells.append("n-grams")
            else:
                cells.append("-")
        lines.append(f"{word:<16}{counts[word]:>6}" + "".join(f"{c:>{COL}}" for c in cells))

    fasttext = models["FastText"]
    lines += ["", "FastText vectors of the OOV words: similarity to a seen relative, and nearest neighbours"]
    for word, relative in OOV_WORDS.items():
        neighbours = ", ".join(w for w, _ in fasttext.most_similar(word, topn=TOP_N))
        lines.append(f"  {word:<15} ~ {relative:<12} {fasttext.similarity(word, relative):.2f}   neighbours: {neighbours}")
    return lines


def experiment_2(models, counts):
    """Rare words: cosine similarity of every rare word with its common relative; - if a word has no vector."""
    lines = ["EXPERIMENT 2: RARE WORDS (cosine similarity)", "",
             f"{'pair':<30}{'counts':>10}" + "".join(f"{name:>{COL}}" for name in models)]
    for rare, common in RARE_PAIRS:
        cells = []
        for wv in models.values():
            cells.append(f"{wv.similarity(rare, common):.3f}" if rare in wv and common in wv else "-")
        lines.append(f"{rare + ' ~ ' + common:<30}{f'{counts[rare]} / {counts[common]}':>10}" + "".join(f"{c:>{COL}}" for c in cells))
    return lines


def experiment_3(models):
    """Morphology: the TOP_N nearest neighbours of every test word in every model."""
    lines = [f"EXPERIMENT 3: MORPHOLOGY ({TOP_N} nearest neighbours)"]
    for word in NEIGHBOUR_WORDS:
        lines += ["", f"{word}:"]
        for name, wv in models.items():
            neighbours = ", ".join(f"{w} ({s:.2f})" for w, s in wv.most_similar(word, topn=TOP_N))
            lines.append(f"  {name:<10}{neighbours}")
    return lines


def experiment_4(models):
    """Analogies a : b = c : ?  The answer is the word closest to b - a + c (the 3 input words are excluded)."""
    lines = [f"EXPERIMENT 4: ANALOGIES (top {TOP_N} answers, * = expected word)"]
    for a, b, c, expected in ANALOGIES:
        lines += ["", f"{a} : {b} = {c} : ?   expected: {expected}"]
        for name, wv in models.items():
            answers = wv.most_similar(positive=[b, c], negative=[a], topn=TOP_N)
            words = [w for w, _ in answers]
            rank = f"rank {words.index(expected) + 1}" if expected in words else f"not in top {TOP_N}"
            shown = ", ".join(("*" if w == expected else "") + w for w in words)
            lines.append(f"  {name:<10}{shown:<70}{rank}")
    return lines


def main():
    models = load_models()
    counts = Counter(SENTENCES_FILE.read_text(encoding="utf-8").split())

    lines = (experiment_1(models, counts) + [""] + experiment_2(models, counts) + [""]
             + experiment_3(models) + [""] + experiment_4(models))
    text = "\n".join(lines) + "\n"
    print(text)
    RESULT_FILE.parent.mkdir(exist_ok=True)
    RESULT_FILE.write_text(text, encoding="utf-8")
    print("saved to:", RESULT_FILE)


if __name__ == "__main__":
    main()

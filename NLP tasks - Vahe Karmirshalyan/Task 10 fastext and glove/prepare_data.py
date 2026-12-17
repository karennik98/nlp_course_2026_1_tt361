"""
prepare_data.py - builds the training data that all 3 models (Word2Vec, FastText, GloVe) use:
    1. the Brown corpus sentences
    2. our hand-written test sentences (Groups 1-6) from data/custom_sentences.txt
Every sentence is lowercased, and only words made of letters are kept (punctuation and numbers are dropped).

Input:  NLTK Brown corpus, data/custom_sentences.txt
Output: data/sentences.txt (one sentence per line, words separated by spaces)

Run from the task folder:
    python prepare_data.py
"""

import re
from collections import Counter
from pathlib import Path

import nltk
from nltk.corpus import brown

TASK_DIR = Path(__file__).parent
CUSTOM_FILE = TASK_DIR / "data" / "custom_sentences.txt"
SENTENCES_FILE = TASK_DIR / "data" / "sentences.txt"
MIN_SENTENCE_LEN = 2        # sentences with fewer words are dropped

# Experiment 1 words: they must not be in our sentences, so that the models never see them
OOV_WORDS = ["teachable", "unteacher", "supercomputer", "miscomputation", "unnaturally"]
# the other experiment words, to check how often they appear
CHECK_WORDS = ["unteachable", "recomputation", "unnaturalness",
               "teach", "teacher", "teaching", "teaches",
               "compute", "computer", "computation", "computed", "computational", "computing",
               "natural", "naturally", "quick", "quickly"]


def clean(tokens):
    """Lowercase, keep only words made of letters. ["The", "end", "."] -> ["the", "end"]"""
    return [t.lower() for t in tokens if t.isalpha()]


def load_brown():
    """All Brown sentences, cleaned; too short ones are dropped."""
    nltk.download("brown", quiet=True)
    sentences = [clean(s) for s in brown.sents()]
    return [s for s in sentences if len(s) >= MIN_SENTENCE_LEN]


def load_custom():
    """Our sentences: one per line, # lines and empty lines skipped, split into words of letters."""
    sentences = []
    for line in CUSTOM_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        sentences.append(re.findall(r"[a-z]+", line.lower()))
    return sentences


def check_no_oov(custom):
    """Stops the script if one of the Experiment 1 OOV words was written into our sentences."""
    found = sorted({w for s in custom for w in s if w in OOV_WORDS})
    if found:
        raise ValueError(f"OOV words found in {CUSTOM_FILE.name}: {found}")


def word_table(brown_counts, custom_counts):
    """How often every experiment word appears: in Brown, in our sentences, in total."""
    lines = [f"{'word':<16}{'brown':>7}{'ours':>6}{'total':>7}"]
    for word in OOV_WORDS + CHECK_WORDS:
        b, c = brown_counts[word], custom_counts[word]
        lines.append(f"{word:<16}{b:>7}{c:>6}{b + c:>7}" + ("   <- OOV word" if word in OOV_WORDS else ""))
    return lines


def main():
    brown_sents = load_brown()
    custom_sents = load_custom()
    check_no_oov(custom_sents)
    sentences = brown_sents + custom_sents

    SENTENCES_FILE.write_text("\n".join(" ".join(s) for s in sentences) + "\n", encoding="utf-8")

    brown_counts = Counter(w for s in brown_sents for w in s)
    custom_counts = Counter(w for s in custom_sents for w in s)
    all_counts = brown_counts + custom_counts
    n_words = sum(all_counts.values())

    print(f"brown sentences:   {len(brown_sents):>9,}  (of {len(brown.sents()):,}; the rest had < {MIN_SENTENCE_LEN} words)")
    print(f"our sentences:     {len(custom_sents):>9,}")
    print(f"total sentences:   {len(sentences):>9,}")
    print(f"total words:       {n_words:>9,}")
    print(f"different words:   {len(all_counts):>9,}")
    print()
    print("\n".join(word_table(brown_counts, custom_counts)))
    print()
    print("saved to:", SENTENCES_FILE)


if __name__ == "__main__":
    main()

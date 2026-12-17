"""
explore_corpus.py - loads the Brown corpus from NLTK and shows what is inside it:
    1. size: files, categories, sentences, words
    2. what the tokens look like: punctuation, numbers, upper case
    3. the most frequent words
    4. how often every word of the 4 experiments appears

Output: results/corpus_stats.txt (the same text is printed)

Run from the task folder:
    python explore_corpus.py
"""

from collections import Counter
from pathlib import Path

import nltk
from nltk.corpus import brown

RESULT_FILE = Path(__file__).parent / "results" / "corpus_stats.txt"
TOP_N = 20          # most frequent words shown

# every word used in the 4 experiments of the task
EXPERIMENT_WORDS = {
    "1. OOV words": ["teachable", "unteacher", "supercomputer", "miscomputation", "unnaturally"],
    "2. Rare words": ["unteachable", "recomputation", "unnaturalness"],
    "2. Common related words": ["teacher", "computation", "natural"],
    "3. Family 1": ["teach", "teacher", "teaching", "teaches"],
    "3. Family 2": ["compute", "computer", "computation", "computed", "computational"],
    "4. Analogy words": ["teacher", "teaching", "computer", "computing", "natural", "naturally", "quick", "quickly"],
}


def load_brown():
    """Downloads the corpus on the first run, then returns it from disk."""
    nltk.download("brown", quiet=True)
    return brown


def size_stats(corpus):
    """Part 1: files, categories, sentences and words, also per category."""
    sentences = corpus.sents()
    words = corpus.words()
    lines = ["1. SIZE", "",
             f"files:                  {len(corpus.fileids()):>10,}",
             f"categories:             {len(corpus.categories()):>10,}",
             f"sentences:              {len(sentences):>10,}",
             f"tokens:                 {len(words):>10,}",
             f"average sentence length {len(words) / len(sentences):>10.1f} tokens",
             "",
             f"{'category':<18}{'files':>7}{'sentences':>11}{'tokens':>10}"]
    for category in corpus.categories():
        n_files = len(corpus.fileids(categories=category))
        n_sents = len(corpus.sents(categories=category))
        n_words = len(corpus.words(categories=category))
        lines.append(f"{category:<18}{n_files:>7}{n_sents:>11,}{n_words:>10,}")
    return lines


def token_stats(words):
    """Part 2: what kinds of tokens the corpus has, and how lowercasing changes the vocabulary."""
    alpha = [w for w in words if w.isalpha()]
    digits = [w for w in words if any(ch.isdigit() for ch in w)]
    punct = [w for w in words if not any(ch.isalnum() for ch in w)]
    capital = [w for w in alpha if w[0].isupper()]
    lines = ["2. TOKENS", "",
             f"alphabetic words:       {len(alpha):>10,}  ({len(alpha) / len(words):.1%})",
             f"with digits:            {len(digits):>10,}  ({len(digits) / len(words):.1%})",
             f"punctuation only:       {len(punct):>10,}  ({len(punct) / len(words):.1%})",
             f"other (it's, mid-1960)  {len(words) - len(alpha) - len(digits) - len(punct):>10,}",
             f"capitalised words:      {len(capital):>10,}  ({len(capital) / len(alpha):.1%} of words)",
             "",
             f"different tokens, as written: {len(set(words)):>8,}",
             f"different tokens, lowercased: {len(set(w.lower() for w in words)):>8,}",
             f"different words,  lowercased: {len(set(w.lower() for w in alpha)):>8,}",
             "",
             "examples of other tokens: " + ", ".join(sorted({w for w in words if not w.isalpha() and any(ch.isalpha() for ch in w)})[:200:20])]
    return lines


def frequent_words(counts):
    """Part 3: the most frequent words and how many words are rare."""
    once = sum(1 for c in counts.values() if c == 1)
    under5 = sum(1 for c in counts.values() if c < 5)
    lines = [f"3. MOST FREQUENT WORDS (lowercased, alphabetic)", "",
             ", ".join(f"{w} ({c:,})" for w, c in counts.most_common(TOP_N)),
             "",
             f"words seen once:         {once:>8,}  ({once / len(counts):.1%} of the vocabulary)",
             f"words seen < 5 times:    {under5:>8,}  ({under5 / len(counts):.1%} of the vocabulary)"]
    return lines


def experiment_words(counts):
    """Part 4: how often every experiment word appears; 0 means the models never see it."""
    lines = ["4. EXPERIMENT WORDS IN BROWN (lowercased)", ""]
    for group, words in EXPERIMENT_WORDS.items():
        lines.append(f"{group}: " + ", ".join(f"{w} ({counts[w]})" for w in words))
    missing = sorted({w for words in EXPERIMENT_WORDS.values() for w in words if counts[w] == 0})
    lines += ["", "never seen: " + ", ".join(missing)]
    return lines


def main():
    corpus = load_brown()
    words = corpus.words()
    counts = Counter(w.lower() for w in words if w.isalpha())

    lines = size_stats(corpus) + [""] + token_stats(words) + [""] + frequent_words(counts) + [""] + experiment_words(counts)
    text = "\n".join(lines) + "\n"
    print(text)
    RESULT_FILE.parent.mkdir(exist_ok=True)
    RESULT_FILE.write_text(text, encoding="utf-8")
    print("saved to:", RESULT_FILE)


if __name__ == "__main__":
    main()

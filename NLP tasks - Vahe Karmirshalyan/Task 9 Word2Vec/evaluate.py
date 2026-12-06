"""
evaluate.py - checks the trained Word2Vec model in two ways:
    1. nearest neighbours of some test words (a check by eye)
    2. the analogy test word_analogy_task_hy.txt  (a : b = c : ?),
       with coverage and accuracy for every section

Input:  models/word2vec.model, data/raw/word_analogy_task_hy.txt
Output: results/evaluation.txt (the same text is printed)

Run from the task folder:
    python evaluate.py
"""

import random
from pathlib import Path

from gensim.models import Word2Vec

TASK_DIR = Path(__file__).parent
MODEL_FILE = TASK_DIR / "models" / "word2vec.model"
ANALOGY_FILE = TASK_DIR / "data" / "raw" / "word_analogy_task_hy.txt"
RESULT_FILE = TASK_DIR / "results" / "evaluation.txt"

TEST_WORDS = ["երևան", "ռուսաստան", "ֆուտբոլ", "դոլար", "կառավարություն",
              "նախագահ", "բանակ", "դպրոց", "երեխա", "հունվար", "կարմիր", "լավ"]
TOP_N = 10          # neighbours shown per test word
N_EXAMPLES = 5      # correct and wrong analogy examples shown


def nearest_neighbours(wv):
    """Part 1: the TOP_N most similar words (cosine similarity) for every test word."""
    lines = ["1. NEAREST NEIGHBOURS", ""]
    for word in TEST_WORDS:
        if word not in wv:
            lines.append(f"{word}: not in the vocabulary")
            continue
        neighbours = [f"{w} ({similarity:.2f})" for w, similarity in wv.most_similar(word, topn=TOP_N)]
        lines.append(f"{word}: " + ", ".join(neighbours))
    return lines


def count_questions(path):
    """Number of questions in every section, in file order: [[section, count], ...]."""
    counts = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(":"):
            counts.append([line.lstrip(": ").strip(), 0])
        elif line.strip():
            counts[-1][1] += 1
    return counts


def table_row(name, total, answered, correct):
    coverage = f"{answered / total:.1%}" if total else "-"
    accuracy = f"{correct / answered:.1%}" if answered else "-"
    return f"{name:<30}{total:>8}{answered:>10}{coverage:>10}{correct:>9}{accuracy:>10}"


def to_lower(word):
    """Undo gensim's uppercasing. "և".upper() is "ԵՒ", so lower() gives "եւ": put "և" back."""
    return word.lower().replace("եւ", "և")


def analogy_examples(wv, questions, title):
    """N_EXAMPLES random questions, with the model's top answer."""
    lines = [title]
    for a, b, c, expected in random.Random(0).sample(questions, min(N_EXAMPLES, len(questions))):
        a, b, c, expected = (to_lower(w) for w in (a, b, c, expected))
        answer = wv.most_similar(positive=[b, c], negative=[a], topn=1)[0][0]
        lines.append(f"  {a} : {b} = {c} : ?   expected {expected}, model says {answer}")
    return lines


def analogy_test(wv):
    """Part 2: the analogy test. A question counts only if all 4 words are in the vocabulary."""
    totals = count_questions(ANALOGY_FILE)
    _, sections = wv.evaluate_word_analogies(str(ANALOGY_FILE), case_insensitive=True)
    *sections, overall = sections                   # the last entry is the total
    assert [s["section"] for s in sections] == [name for name, _ in totals]

    lines = ["2. ANALOGY TEST  (a : b = c : ?)", "",
             f"{'section':<30}{'total':>8}{'answered':>10}{'coverage':>10}{'correct':>9}{'accuracy':>10}"]
    for (name, total), section in zip(totals, sections):
        correct = len(section["correct"])
        answered = correct + len(section["incorrect"])
        lines.append(table_row(name, total, answered, correct))

    correct = len(overall["correct"])
    answered = correct + len(overall["incorrect"])
    lines.append(table_row("TOTAL", sum(total for _, total in totals), answered, correct))
    lines.append("")
    lines += analogy_examples(wv, overall["correct"], "Correct examples:")
    lines += analogy_examples(wv, overall["incorrect"], "Wrong examples:")
    return lines


def main():
    wv = Word2Vec.load(str(MODEL_FILE)).wv          # only the word vectors are needed
    lines = nearest_neighbours(wv) + [""] + analogy_test(wv)
    text = "\n".join(lines) + "\n"
    print(text)
    RESULT_FILE.parent.mkdir(exist_ok=True)
    RESULT_FILE.write_text(text, encoding="utf-8")
    print("saved to:", RESULT_FILE)


if __name__ == "__main__":
    main()

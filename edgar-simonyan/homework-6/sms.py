import csv
import json
import math
import re
import sys
from collections import Counter

from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def train(rows, eps=0.01):
    vocabulary = {word for _, text in rows for word in tokenize(text)}
    size = len(vocabulary) + 1
    models = {}
    for cls in ("ham", "spam"):
        messages = [tokenize(text) for label, text in rows if label == cls]
        initial, pairs, outgoing = Counter(), Counter(), Counter()
        for words in messages:
            if words:
                initial[words[0]] += 1
            for first, second in zip(words, words[1:]):
                pairs[first, second] += 1
                outgoing[first] += 1
        models[cls] = (
            math.log(len(messages) / len(rows)),
            initial,
            initial.total(),
            pairs,
            outgoing,
        )

    def score(cls, words):
        prior, initial, initial_total, pairs, outgoing = models[cls]
        if not words:
            return prior
        result = prior + math.log(
            (initial[words[0]] + eps) / (initial_total + eps * size)
        )
        for first, second in zip(words, words[1:]):
            result += math.log(
                (pairs[first, second] + eps) / (outgoing[first] + eps * size)
            )
        return result

    def predict(text):
        words = [
            word if word in vocabulary else "<UNK>" for word in tokenize(text)
        ]
        return max(models, key=lambda cls: score(cls, words))

    return predict, len(vocabulary)


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8-sig", newline="") as file:
        rows = [
            (row["Category"].strip().lower(), row["Message"])
            for row in csv.DictReader(file)
        ]
    train_rows, test_rows = train_test_split(
        rows,
        test_size=0.2,
        random_state=42,
        stratify=[label for label, _ in rows],
    )
    predict, vocabulary_size = train(train_rows)
    actual = [label for label, _ in test_rows]
    predicted = [predict(text) for _, text in test_rows]
    matrix = confusion_matrix(actual, predicted, labels=["ham", "spam"])
    seen = {text for _, text in train_rows}
    print(
        json.dumps(
            {
                "train": dict(Counter(label for label, _ in train_rows)),
                "test": dict(Counter(actual)),
                "vocab": vocabulary_size,
                "cm": matrix.tolist(),
                "overlap": sum(text in seen for _, text in test_rows),
            },
            indent=2,
        )
    )

import csv
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

DATA_FILE = Path(__file__).parent / "spam.csv"

CLASSES = ["spam", "ham"]
TRAIN_SHARE = 0.8
EPSILONS = [1, 0.1, 0.01, 0.001]  # candidates for the smoothing constant in the two formulas
SEED = 42  # same train/test split on every run


def load_messages(path):  # list of (label, message), first row is the header
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return [(row[0].strip().lower(), row[1]) for row in rows[1:] if len(row) >= 2]


def preprocess(message):  # lowercase, keep only letters and digits, split into words
    return re.sub(r"[^a-z0-9]+", " ", message.lower()).split()


def split_data(messages):  # shuffle, then 80% for the first part and 20% for the second
    messages = messages[:]
    random.Random(SEED).shuffle(messages)
    border = int(len(messages) * TRAIN_SHARE)
    return messages[:border], messages[border:]


class MarkovChain:  # one chain per class: counts of first words and of word -> next word
    def __init__(self):
        self.messages = 0  # N in the formula
        self.first_words = Counter()  # count(s1 = i)
        self.transitions = defaultdict(Counter)  # count(i -> j)
        self.outgoing = Counter()  # count(i) = number of transitions that start in i
        self.vocabulary = set()

    def add(self, words):
        self.messages += 1
        self.vocabulary.update(words)
        if words:
            self.first_words[words[0]] += 1
        for word, next_word in zip(words, words[1:]):
            self.transitions[word][next_word] += 1
            self.outgoing[word] += 1

    def log_initial(self, word, epsilon, vocabulary_size):  # log (count(s1 = i) + e) / (N + e * M)
        return math.log((self.first_words[word] + epsilon) / (self.messages + epsilon * vocabulary_size))

    def log_transition(self, word, next_word, epsilon, vocabulary_size):  # log (count(i -> j) + e) / (count(i) + e * M)
        count = self.transitions[word][next_word] if word in self.transitions else 0
        return math.log((count + epsilon) / (self.outgoing[word] + epsilon * vocabulary_size))

    def log_likelihood(self, words, epsilon, vocabulary_size):  # log P(M | class)
        if not words:
            return 0.0
        total = self.log_initial(words[0], epsilon, vocabulary_size)
        for word, next_word in zip(words, words[1:]):
            total += self.log_transition(word, next_word, epsilon, vocabulary_size)
        return total


class SpamClassifier:
    def __init__(self, epsilon):
        self.epsilon = epsilon

    def train(self, messages):
        self.chains = {label: MarkovChain() for label in CLASSES}
        for label, message in messages:
            self.chains[label].add(preprocess(message))
        self.log_priors = {  # log P(class) = log(messages of the class / all messages)
            label: math.log(self.chains[label].messages / len(messages)) for label in CLASSES
        }
        # M: both chains are smoothed over the same words, so their probabilities can be compared
        self.vocabulary_size = len(self.chains["spam"].vocabulary | self.chains["ham"].vocabulary)

    def scores(self, message):  # log P(class | M) up to the shared constant log P(M)
        words = preprocess(message)
        return {
            label: self.chains[label].log_likelihood(words, self.epsilon, self.vocabulary_size)
            + self.log_priors[label]
            for label in CLASSES
        }

    def predict(self, message):
        scores = self.scores(message)
        return "spam" if scores["spam"] > scores["ham"] else "ham"


def evaluate(classifier, messages):  # counts of (true label, predicted label)
    return Counter((label, classifier.predict(message)) for label, message in messages)


def accuracy(results):
    return (results[("spam", "spam")] + results[("ham", "ham")]) / sum(results.values())


def choose_epsilon(train):  # the test set is not used here: 20% of the training messages are held out
    fit_part, validation_part = split_data(train)
    classifier = SpamClassifier(EPSILONS[0])
    classifier.train(fit_part)
    scores = {}
    for epsilon in EPSILONS:
        classifier.epsilon = epsilon  # the counts stay the same, only the smoothing changes
        scores[epsilon] = accuracy(evaluate(classifier, validation_part))
        print(f"epsilon = {epsilon}: validation accuracy {scores[epsilon]:.4f}")
    return max(scores, key=scores.get)


def main():
    messages = load_messages(DATA_FILE)
    labels = Counter(label for label, _message in messages)
    print(f"Loaded {len(messages)} messages: {labels['spam']} spam, {labels['ham']} ham")

    train, test = split_data(messages)
    print(f"Train: {len(train)} messages, test: {len(test)} messages\n")

    print("=== Choosing epsilon ===")
    epsilon = choose_epsilon(train)
    print(f"Best: epsilon = {epsilon}\n")

    classifier = SpamClassifier(epsilon)
    classifier.train(train)

    print("=== Training ===")
    for label in CLASSES:
        chain = classifier.chains[label]
        print(f"{label}: {chain.messages} messages, log prior {classifier.log_priors[label]:.4f}, "
              f"vocabulary {len(chain.vocabulary)} words, {sum(chain.outgoing.values())} transitions")
    print(f"Shared vocabulary M = {classifier.vocabulary_size} words\n")

    print("=== Example predictions ===")
    for label, message in test[:5]:
        scores = classifier.scores(message)
        print(f"{message[:60]!r}")
        print(f"  log P(spam|M) = {scores['spam']:.2f}, log P(ham|M) = {scores['ham']:.2f}"
              f" -> {classifier.predict(message)} (true: {label})")
    print()

    print("=== Evaluation on the test set ===")
    results = evaluate(classifier, test)
    correct = results[("spam", "spam")] + results[("ham", "ham")]
    print(f"Accuracy: {correct}/{len(test)} = {accuracy(results):.4f}")
    print(f"Spam messages: {results[('spam', 'spam')]} found, {results[('spam', 'ham')]} missed")
    print(f"Ham messages:  {results[('ham', 'ham')]} kept, {results[('ham', 'spam')]} marked as spam")
    ham_share = sum(1 for label, _message in test if label == "ham") / len(test)
    print(f"For comparison, always answering 'ham' gives {ham_share:.4f}")


if __name__ == "__main__":
    main()

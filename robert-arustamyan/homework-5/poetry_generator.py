import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

POEM_FILE = Path(__file__).parent / "robert_frost.txt"

END = "END"  # token after the last word of a line
NUM_LINES = 4
WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*")  # letters, an apostrophe is kept only inside a word (don't)


def read_lines(path):  # file is read line by line, a missing or unreadable file stops the program
    try:
        with open(path, encoding="utf-8") as f:
            return [line for line in f]
    except FileNotFoundError:
        sys.exit(f"Error: file '{path}' was not found")
    except OSError as error:
        sys.exit(f"Error: cannot read '{path}': {error}")


def tokenize(line):  # remove punctuation, convert to lowercase, split into words
    return WORD.findall(line.lower())


def to_probabilities(counts):  # P(word) = count(word) / total_count
    total = sum(counts.values())
    return {word: count / total for word, count in counts.items()}


def train(lines):
    initial_counts = Counter()  # count(w1 as first word)
    first_order_counts = defaultdict(Counter)  # count(w[t-1], w[t])
    second_order_counts = defaultdict(Counter)  # count(w[t-2], w[t-1], w[t])

    for line in lines:
        words = tokenize(line)
        if not words:  # empty lines between the stanzas
            continue
        initial_counts[words[0]] += 1
        words.append(END)
        for previous, word in zip(words, words[1:]):
            first_order_counts[previous][word] += 1
        for before_previous, previous, word in zip(words, words[1:], words[2:]):
            second_order_counts[(before_previous, previous)][word] += 1

    initial = to_probabilities(initial_counts)  # P(w1)
    first_order = {word: to_probabilities(counts) for word, counts in first_order_counts.items()}  # P(w[t] | w[t-1])
    second_order = {pair: to_probabilities(counts) for pair, counts in second_order_counts.items()}  # P(w[t] | w[t-2], w[t-1])
    return initial, first_order, second_order


def choose_word(probabilities):  # cumulative probability method
    r = random.random()  # a point on the number line from 0 to 1
    cumulative = 0.0
    for word, probability in probabilities.items():
        cumulative += probability
        if r < cumulative:
            return word
    return word  # r was above the last sum only because of rounding


def generate_line(initial, first_order, second_order):
    words = [choose_word(initial)]  # w1 from P(w1)
    word = choose_word(first_order[words[0]])  # w2 from P(w2 | w1)
    while word != END:
        words.append(word)
        word = choose_word(second_order[(words[-2], words[-1])])  # w[t] from P(w[t] | w[t-2], w[t-1])
    return " ".join(words)


def print_top(title, probabilities, count=5):
    top = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)[:count]
    print(title + ": " + ", ".join(f"{word} {probability:.3f}" for word, probability in top))


def main():
    lines = read_lines(POEM_FILE)
    initial, first_order, second_order = train(lines)

    print(f"Lines with words: {sum(1 for line in lines if tokenize(line))}")
    print(f"Initial words: {len(initial)}")
    print(f"First-order states: {len(first_order)}")
    print(f"Second-order states: {len(second_order)}\n")

    print("=== Examples from the three dictionaries ===")
    print_top("P(w1)", initial)
    print_top("P(w | 'the')", first_order["the"])
    print_top("P(w | 'in', 'the')", second_order[("in", "the")])
    print()

    print(f"=== Generated poem ({NUM_LINES} lines) ===")
    for _ in range(NUM_LINES):
        print(generate_line(initial, first_order, second_order))


if __name__ == "__main__":
    main()

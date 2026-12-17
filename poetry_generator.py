import random
import re
from collections import Counter, defaultdict

END_TOKEN = "END"


def load_lines(filepath="robert_frost.txt"):
    cleaned_lines = []

    try:
        with open(filepath, "r", encoding="utf-8") as file_obj:
            for line in file_obj:
                lowered = line.lower()
                no_punct = re.sub(r"[^a-z0-9'\s]", "", lowered)
                tokens = [tok.strip("'") for tok in no_punct.split()]
                tokens = [tok for tok in tokens if tok]

                if tokens:
                    cleaned_lines.append(tokens)

    except FileNotFoundError:
        print(f"Չհաջողվեց գտնել '{filepath}' ֆայլը։")
        raise SystemExit(1)

    except OSError as err:
        print(f"Ֆայլի ընթերցման խնդիր՝ {err}")
        raise SystemExit(1)

    return cleaned_lines


def build_markov_models(poem_lines):
    start_counts = Counter()
    order1_counts = defaultdict(Counter)
    order2_counts = defaultdict(Counter)

    for tokens in poem_lines:
        seq = tokens + [END_TOKEN]
        start_counts[seq[0]] += 1

        for idx in range(len(seq) - 1):
            curr_w = seq[idx]
            next_w = seq[idx + 1]
            order1_counts[curr_w][next_w] += 1

        for idx in range(len(seq) - 2):
            bigram = (seq[idx], seq[idx + 1])
            third_w = seq[idx + 2]
            order2_counts[bigram][third_w] += 1

    line_count = len(poem_lines)

    start_probs = {
        word: count / line_count
        for word, count in start_counts.items()
    }

    order1_probs = {}
    for prev_word, follow_counter in order1_counts.items():
        total = sum(follow_counter.values())
        order1_probs[prev_word] = {
            word: count / total
            for word, count in follow_counter.items()
        }

    order2_probs = {}
    for pair, follow_counter in order2_counts.items():
        total = sum(follow_counter.values())
        order2_probs[pair] = {
            word: count / total
            for word, count in follow_counter.items()
        }

    return start_probs, order1_probs, order2_probs


def select_cumulative(prob_map):
    draw = random.random()
    acc = 0.0

    for candidate, probability in prob_map.items():
        acc += probability
        if draw < acc:
            return candidate

    return list(prob_map.keys())[-1]


def select_deterministic(prob_map, used_words=None):
    if used_words is None:
        used_words = set()

    available = [
        (word, probability)
        for word, probability in prob_map.items()
        if word not in used_words
    ]

    if not available:
        available = list(prob_map.items())

    best_word = max(available, key=lambda item: item[1])[0]
    used_words.add(best_word)

    return best_word


def compose_verse_line(start_probs, order1_probs, order2_probs,
                       chooser, limit=15, used_starts=None):

    if used_starts is None:
        used_starts = set()

    if chooser == select_deterministic:
        available_starts = {
            word: probability
            for word, probability in start_probs.items()
            if word not in used_starts
        }

        if not available_starts:
            available_starts = start_probs

        first_word = chooser(available_starts)
        used_starts.add(first_word)

    else:
        first_word = chooser(start_probs)

    verse = [first_word]

    if first_word not in order1_probs:
        return " ".join(verse)

    second_word = chooser(order1_probs[first_word])

    if second_word == END_TOKEN:
        return " ".join(verse)

    verse.append(second_word)

    while len(verse) < limit:
        state_pair = (verse[-2], verse[-1])

        if state_pair in order2_probs:
            next_word = chooser(order2_probs[state_pair])
        else:
            last_word = verse[-1]

            if last_word not in order1_probs:
                break

            next_word = chooser(order1_probs[last_word])

        if next_word == END_TOKEN:
            break

        verse.append(next_word)

    return " ".join(verse)


if __name__ == "__main__":
    lines_data = load_lines("robert_frost.txt")

    p_start, p_first, p_second = build_markov_models(lines_data)

    print("Cumulative (պատահական)")
    for _ in range(4):
        print(compose_verse_line(
            p_start, p_first, p_second, select_cumulative
        ))

    print("\nDeterministic (ամենամեծ հավանականությամբ)")
    used_starts = set()

    for _ in range(4):
        print(compose_verse_line(
            p_start, p_first, p_second,
            select_deterministic,
            used_starts=used_starts
        ))

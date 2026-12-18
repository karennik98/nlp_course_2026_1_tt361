import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


def normalize(counts):
    return {word: count / counts.total() for word, count in counts.items()}


def read_poem(path):
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as error:
        raise SystemExit(f"Could not read {path}: {error}")

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    first = next(
        (
            index
            for index, line in enumerate(lines)
            if line.lower().startswith("two roads diverged in a yellow wood")
        ),
        None,
    )
    last = next(
        (
            index
            for index, line in enumerate(lines)
            if first is not None
            and index >= first
            and line.lower().startswith("and that has made all the difference")
        ),
        None,
    )
    if first is None or last is None:
        raise SystemExit("The Road Not Taken could not be located in the input.")
    return [re.findall(r"[a-z]+", line.lower()) for line in lines[first : last + 1]]


def train(lines):
    starts = Counter()
    one_word, two_words = defaultdict(Counter), defaultdict(Counter)
    for words in lines:
        starts[words[0]] += 1
        extended = words + ["END"]
        for current, following in zip(extended, extended[1:]):
            one_word[current][following] += 1
        for first, second, following in zip(
            extended, extended[1:], extended[2:]
        ):
            two_words[first, second][following] += 1
    return (
        normalize(starts),
        {key: normalize(counts) for key, counts in one_word.items()},
        {key: normalize(counts) for key, counts in two_words.items()},
    )


def generate(model, rng):
    starts, one_word, two_words = model

    def draw(distribution):
        return rng.choices(
            list(distribution), weights=list(distribution.values()), k=1
        )[0]

    line = [draw(starts)]
    while True:
        distribution = (
            one_word[line[-1]]
            if len(line) == 1
            else two_words[tuple(line[-2:])]
        )
        word = draw(distribution)
        if word == "END":
            return " ".join(line)
        line.append(word)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?", type=Path, default=Path("robert_frost.txt"))
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    lines = read_poem(args.path)
    model = train(lines)
    rng = random.Random(args.seed)
    print(
        json.dumps(
            {
                "lines": len(lines),
                "tokens": sum(map(len, lines)),
                "start": model[0],
                "roads": model[1]["roads"],
                "ina": model[2]["in", "a"],
                "poem": [generate(model, rng) for _ in range(4)],
            },
            indent=2,
        )
    )

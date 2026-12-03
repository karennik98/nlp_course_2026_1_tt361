import csv
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

DATA_FILE = Path(__file__).parent / "student_data.csv"

MOODS = ["H", "S"]  # hidden states: Happy, Sad
COLORS = ["R", "G", "B"]  # observations: Red, Green, Blue
MOOD_NAMES = {"H": "Happy", "S": "Sad"}
COLOR_NAMES = {"R": "Red", "G": "Green", "B": "Blue"}

TEST_COLORS = ["R", "B", "G"]  # new observed sequence from the task


def load_sequences(path):  # one list of (mood, color) per student, sorted by day
    by_student = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_student[row["StudentID"]].append((int(row["Day"]), row["Mood"], row["ShirtColor"]))
    return [[(mood, color) for _day, mood, color in sorted(days)] for days in by_student.values()]


def initial_probabilities(sequences):  # P(M1) = Count(M1 on first day) / total students
    first_moods = Counter(sequence[0][0] for sequence in sequences)
    return {mood: first_moods[mood] / len(sequences) for mood in MOODS}


def transition_matrix(sequences):  # P(M2|M1) = Count(M1 -> M2) / Count(M1)
    pairs = Counter()
    for sequence in sequences:  # transitions never cross from one student to the next
        for (mood, _), (next_mood, _) in zip(sequence, sequence[1:]):
            pairs[(mood, next_mood)] += 1
    matrix = {}
    for mood in MOODS:
        # Count(M1) = days where M1 has a next day, so each row adds up to 1
        total = sum(pairs[(mood, next_mood)] for next_mood in MOODS)
        matrix[mood] = {next_mood: pairs[(mood, next_mood)] / total for next_mood in MOODS}
    return matrix, pairs


def emission_matrix(sequences):  # P(C|M) = Count(C, M) / Count(M)
    pairs = Counter(pair for sequence in sequences for pair in sequence)
    matrix = {}
    for mood in MOODS:
        total = sum(pairs[(mood, color)] for color in COLORS)
        matrix[mood] = {color: pairs[(mood, color)] / total for color in COLORS}
    return matrix, pairs


def joint_probability(moods, colors, initial, transition, emission):
    # P(M1..Mn, C1..Cn) = P(M1) * P(C1|M1) * P(M2|M1) * P(C2|M2) * ...
    probability = initial[moods[0]] * emission[moods[0]][colors[0]]
    for previous, mood, color in zip(moods, moods[1:], colors[1:]):
        probability *= transition[previous][mood] * emission[mood][color]
    return probability


def print_matrix(title, row_label, rows, columns, matrix, names):
    print(title)
    print(f"{row_label:<10}" + "".join(f"{names[column]:>10}" for column in columns))
    for row in rows:
        print(f"{MOOD_NAMES[row]:<10}" + "".join(f"{matrix[row][column]:>10.4f}" for column in columns))
    print()


def main():
    sequences = load_sequences(DATA_FILE)
    days = sum(len(sequence) for sequence in sequences)
    print(f"Loaded {len(sequences)} students, {days} days in total\n")

    print("=== Part 1: Parameter Learning ===\n")

    initial = initial_probabilities(sequences)
    print("Initial probability distribution P(M1)")
    for mood in MOODS:
        print(f"P({mood}) = {initial[mood]:.4f}")
    print()

    transition, transition_counts = transition_matrix(sequences)
    print("Transition counts Count(M1 -> M2)")
    for mood, next_mood in product(MOODS, repeat=2):
        print(f"{mood} -> {next_mood}: {transition_counts[(mood, next_mood)]}")
    print()
    print_matrix("Transition matrix P(M2|M1)", "From \\ To", MOODS, MOODS, transition, MOOD_NAMES)

    emission, emission_counts = emission_matrix(sequences)
    print("Emission counts Count(C, M)")
    for mood, color in product(MOODS, COLORS):
        print(f"{mood}, {color}: {emission_counts[(mood, color)]}")
    print()
    print_matrix("Emission matrix P(C|M)", "Mood", MOODS, COLORS, emission, COLOR_NAMES)

    print("=== Part 2: Testing Model ===\n")
    print(f"Observed shirt colors: {', '.join(TEST_COLORS)}\n")

    results = []
    for moods in product(MOODS, repeat=len(TEST_COLORS)):  # all 2^3 = 8 mood sequences
        probability = joint_probability(moods, TEST_COLORS, initial, transition, emission)
        results.append((moods, probability))
        print(f"P({','.join(moods)}, {','.join(TEST_COLORS)}) = {probability:.6f}")
    print()

    best_moods, best_probability = max(results, key=lambda result: result[1])
    print(f"Most likely sequence: {{{','.join(best_moods)}}}"
          f" = {' -> '.join(MOOD_NAMES[mood] for mood in best_moods)}")
    print(f"argmax P(M1,M2,M3,{','.join(TEST_COLORS)}) = {best_probability:.6f}")


if __name__ == "__main__":
    main()

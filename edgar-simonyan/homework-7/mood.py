import csv
import itertools
import json
import math
import sys
from collections import Counter, defaultdict
from fractions import Fraction


students = defaultdict(list)
with open(sys.argv[1], encoding="utf-8-sig", newline="") as file:
    for row in csv.DictReader(file):
        students[row["StudentID"]].append(
            (int(row["Day"]), row["Mood"], row["ShirtColor"])
        )

start, edges, shown = Counter(), defaultdict(Counter), defaultdict(Counter)
for days in students.values():
    days.sort()
    start[days[0][1]] += 1
    for _, mood, color in days:
        shown[mood][color] += 1
    for (_, mood, _), (_, next_mood, _) in zip(days, days[1:]):
        edges[mood][next_mood] += 1


def probability(counts, key):
    return Fraction(counts[key], counts.total())


paths = {}
for first, second, third in itertools.product("HS", repeat=3):
    factors = [
        probability(start, first),
        probability(shown[first], "R"),
        probability(edges[first], second),
        probability(shown[second], "B"),
        probability(edges[second], third),
        probability(shown[third], "G"),
    ]
    joint = math.prod(factors)
    paths[first + second + third] = {
        "factors": [str(factor) for factor in factors],
        "joint": str(joint),
        "value": float(joint),
    }

print(json.dumps({"start": start, "edges": edges, "shown": shown, "paths": paths}, indent=2))

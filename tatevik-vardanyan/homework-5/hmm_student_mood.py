import itertools
import pandas as pd

STATES = ["H", "S"]
COLORS = ["R", "G", "B"]

# 1. Տվյալների կարդալ
try:
    df = pd.read_csv("student_data.csv")
except FileNotFoundError:
    raise SystemExit("Սխալ: 'student_data.csv' ֆայլը չի գտնվել")
df = df.sort_values(["StudentID", "Day"]).reset_index(drop=True)

# 2. Part 1: պարամետրերի սովորեցում
# Initial: P(M1) = Count(M1 առաջին օրը) / ուսանողների ընդհանուր թիվ
first_days = df[df["Day"] == df.groupby("StudentID")["Day"].transform("min")]
n_students = df["StudentID"].nunique()
pi = {s: (first_days["Mood"] == s).sum() / n_students for s in STATES}

# Transition: P(M2|M1) = Count(M1->M2) / Count(M1 որին հաջորդել է օր)
trans_c = {a: {b: 0 for b in STATES} for a in STATES}
for _, g in df.groupby("StudentID"):
    moods = list(g["Mood"])
    for a, b in zip(moods, moods[1:]):
        trans_c[a][b] += 1
A = {a: {b: trans_c[a][b] / sum(trans_c[a].values()) for b in STATES} for a in STATES}

# Emission: P(C|M) = Count(C,M) / Count(M)
B = {}
for s in STATES:
    sub = df[df["Mood"] == s]
    B[s] = {c: (sub["ShirtColor"] == c).sum() / len(sub) for c in COLORS}

print("Initial probabilities (pi):")
print(pd.DataFrame(pi, index=["P"]).round(4), "\n")
print("Transition matrix A (տող = From, սյուն = To):")
print(pd.DataFrame(A).T.round(4), "\n")
print("Emission matrix B (տող = State, սյուն = Color):")
print(pd.DataFrame(B).T.round(4), "\n")

# 3. Part 2: թեստավորում, դիտարկում R, B, G
obs = ["R", "B", "G"]
results = []
for seq in itertools.product(STATES, repeat=3):
    m1, m2, m3 = seq
    p = (pi[m1] * B[m1][obs[0]] *
         A[m1][m2] * B[m2][obs[1]] *
         A[m2][m3] * B[m3][obs[2]])
    results.append((seq, p))

print(f"Բոլոր հաջորդականությունները դիտարկման {obs} համար.")
for seq, p in results:
    print(f"{','.join(seq):8s} {p:.6f}")

best_seq, best_p = max(results, key=lambda x: x[1])
print(f"\nԱմենահավանական հաջորդականություն: {','.join(best_seq)}  (P = {best_p:.6f})")

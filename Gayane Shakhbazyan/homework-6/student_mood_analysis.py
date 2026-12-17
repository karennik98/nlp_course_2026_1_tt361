import itertools
import pandas as pd

# Քայլ 1․ Կարդալ տվյալները և կարգավորել
df = pd.read_csv("student_data.csv").sort_values(["StudentID", "Day"]).reset_index(drop=True)

# Քայլ 2․Պարամետրերի ուսուցում

# 2.1 Սկզբնական հավանականություններ (Day == 1)
first_day = df[df["Day"] == 1]
total_students = first_day["StudentID"].nunique()
init_probs = {
    m: (first_day["Mood"] == m).sum() / total_students
    for m in ["H", "S"]
}

# 2.2 Day t -> Day t+1 յուրաքանչյուր ուսանողի համար
transitions = []
for _, grp in df.groupby("StudentID"):
  grp = grp.sort_values("Day").reset_index(drop=True)
  for i in range(len(grp) - 1):
    transitions.append((grp.loc[i, "Mood"], grp.loc[i + 1, "Mood"]))

trans_df = pd.DataFrame(transitions, columns=["From", "To"])
trans_matrix = {}
for m1 in ["H", "S"]:
  from_total = (trans_df["From"] == m1).sum()
  trans_matrix[m1] = {
      m2: ((trans_df["From"] == m1) & (trans_df["To"] == m2)).sum() / from_total
      for m2 in ["H", "S"]
  }

# 2.3 P(Color | Mood)
emit_matrix = {}
for m in ["H", "S"]:
  mood_total = (df["Mood"] == m).sum()
  emit_matrix[m] = {
      c: ((df["Mood"] == m) & (df["ShirtColor"] == c)).sum() / mood_total
      for c in ["R", "G", "B"]
  }

print("1. Initial Probabilities:", init_probs)
print("\n2. Transition Matrix (rows=From, cols=To):")
print(pd.DataFrame(trans_matrix).T[["H", "S"]].round(6))
print("\n3. Emission Matrix (rows=Mood, cols=ShirtColor):")
print(pd.DataFrame(emit_matrix).T[["R", "G", "B"]].round(6))

# Քայլ3․ Հաշվել հավանականությունները դիտարկված [R, B, G] գույների համար
obs = ["R", "B", "G"]
rows = []

for m1, m2, m3 in itertools.product(["H", "S"], repeat=3):
  prob = (
      init_probs[m1]
      * emit_matrix[m1][obs[0]]
      * trans_matrix[m1][m2]
      * emit_matrix[m2][obs[1]]
      * trans_matrix[m2][m3]
      * emit_matrix[m3][obs[2]]
  )
  rows.append({"Sequence": f"({m1}, {m2}, {m3})", "Probability": prob})

result_df = pd.DataFrame(rows).sort_values("Probability", ascending=False)
print("\n4. Sequence Probabilities for [R, B, G]:")
print(result_df.to_string(index=False))

best_seq = result_df.iloc[0]
print(
    f"\nMost likely mood sequence: {best_seq['Sequence']} with probability"
    f" {best_seq['Probability']:.8f}"
)

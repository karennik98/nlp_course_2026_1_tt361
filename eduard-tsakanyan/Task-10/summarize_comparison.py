# Lab 10 - Summarize saved comparison results
# Eduard Tsakanyan, TT361
import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
MODELS = ['Word2Vec', 'FastText', 'GloVe']


def main():
    with (ROOT / 'comparison.csv').open(encoding='utf-8', newline='') as file:
        rows = list(csv.DictReader(file))
    for model in MODELS:
        subset = [row for row in rows if row['Model'] == model]
        unseen = [row for row in subset if row['Experiment'] == 'OOV'
                  and row['Result'] != 'in vocabulary']
        available = sum(row['Result'] == 'OOV vector available' for row in unseen)
        similarities = [float(row['Result']) for row in subset
                        if row['Experiment'] == 'Rare words' and row['Result'] != 'unavailable']
        print(model)
        print(f'  Unseen words represented: {available}/{len(unseen)}')
        print(f'  Mean cosine on the three rare pairs: {mean(similarities):.4f}')
        for row in subset:
            if row['Experiment'] == 'Analogy':
                print(f'  {row["Query"]}: {row["Result"].split(",")[0]}')
        print()


if __name__ == '__main__':
    main()

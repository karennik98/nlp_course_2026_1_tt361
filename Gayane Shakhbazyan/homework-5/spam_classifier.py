import math
import re
from collections import Counter, defaultdict
import pandas as pd

SMOOTHING = 1.0


def clean_message(raw_text):
    normalized = str(raw_text).lower()
    stripped = re.sub(r"[^a-z0-9\s]", " ", normalized)
    return [token for token in stripped.split() if token]


def read_dataset(csv_path="spam.csv"):
    try:
        data = pd.read_csv(csv_path, encoding="utf-8")
    except UnicodeDecodeError:
        data = pd.read_csv(csv_path, encoding="latin-1")

    if "label" not in data.columns or "message" not in data.columns:
        data = data.rename(columns={data.columns[0]: "label", data.columns[1]: "message"})

    subset = data[["label", "message"]].dropna().copy()
    subset["label"] = subset["label"].astype(str).str.strip().str.lower()
    return subset


def split_dataset(df, ratio=0.2, random_seed=42):
    shuffled = df.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    split_idx = int(len(shuffled) * (1.0 - ratio))
    return shuffled.iloc[:split_idx], shuffled.iloc[split_idx:]


class ClassMarkovChain:
    def __init__(self):
        self.initial_freq = Counter()
        self.transition_freq = defaultdict(Counter)
        self.outgoing_total = Counter()
        self.doc_count = 0

    def fit_sequence(self, tokens):
        if not tokens:
            return
        self.doc_count += 1
        self.initial_freq[tokens[0]] += 1

        for prev_tok, curr_tok in zip(tokens, tokens[1:]):
            self.transition_freq[prev_tok][curr_tok] += 1
            self.outgoing_total[prev_tok] += 1

    def score_sequence(self, tokens, vocab_size, eps=SMOOTHING):
        if not tokens:
            return 0.0

        denom_init = self.doc_count + eps * vocab_size
        log_prob = math.log((self.initial_freq[tokens[0]] + eps) / denom_init)

        for prev_tok, curr_tok in zip(tokens, tokens[1:]):
            pair_cnt = self.transition_freq[prev_tok][curr_tok]
            from_cnt = self.outgoing_total[prev_tok]
            trans_prob = (pair_cnt + eps) / (from_cnt + eps * vocab_size)
            log_prob += math.log(trans_prob)

        return log_prob


class MarkovBayesSpamFilter:
    def __init__(self, smoothing=SMOOTHING):
        self.smoothing = smoothing
        self.class_chains = {}
        self.priors_log = {}
        self.vocab_size = 0

    def train(self, train_df):
        self.class_chains = {
            "spam": ClassMarkovChain(),
            "ham": ClassMarkovChain(),
        }
        unique_words = set()

        for row_label, row_msg in zip(train_df["label"], train_df["message"]):
            tokens = clean_message(row_msg)
            unique_words.update(tokens)
            if row_label in self.class_chains:
                self.class_chains[row_label].fit_sequence(tokens)

        self.vocab_size = len(unique_words)
        total_docs = sum(chain.doc_count for chain in self.class_chains.values())

        for cls_name, chain in self.class_chains.items():
            self.priors_log[cls_name] = math.log(chain.doc_count / total_docs)

    def classify(self, text):
        tokens = clean_message(text)
        posterior_logs = {}
        for cls_name, chain in self.class_chains.items():
            ll = chain.score_sequence(tokens, self.vocab_size, self.smoothing)
            posterior_logs[cls_name] = ll + self.priors_log[cls_name]

        return "spam" if posterior_logs["spam"] > posterior_logs["ham"] else "ham"


if __name__ == "__main__":
    full_df = read_dataset("spam.csv")
    train_set, test_set = split_dataset(full_df, ratio=0.2, random_seed=42)

    model = MarkovBayesSpamFilter(smoothing=1.0)
    model.train(train_set)

    predicted_labels = [model.classify(msg) for msg in test_set["message"]]
    matches = sum(pred == true for pred, true in zip(predicted_labels, test_set["label"]))
    acc = matches / len(test_set)

    print(f"Train: {len(train_set)}, Test: {len(test_set)}, Vocabulary: {model.vocab_size}")
    print(f"Accuracy: {acc:.4f}")

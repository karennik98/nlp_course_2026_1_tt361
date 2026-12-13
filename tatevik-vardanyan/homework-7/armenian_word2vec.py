import argparse
import os
import re
import unicodedata
from collections import Counter

from gensim.models import Word2Vec

VECTOR_SIZE = 300
WINDOW = 5
NEGATIVE = 15
EPOCHS = 20
MIN_COUNT = 5          # remove rare words (frequency < 5)
SG = 1                 # 1 = Skip-gram

CATEGORIES = ["accidents", "culture", "economy", "politics", "society", "sport", "weather"]

DATE_RE = re.compile(r"\b\d{1,4}[./-]\d{1,2}[./-]\d{1,4}\b")      # 12.05.2020, 2020-05-12
TIME_RE = re.compile(r"\b\d{1,2}[:.]\d{2}(?::\d{2})?\b")           # 14:30, 9.45
NUM_RE = re.compile(r"[\d]+")                                      # any remaining number
SENT_SPLIT_RE = re.compile(r"[։:.!?…\n]+")                         # Armenian '։' and ':' are full stops
ARM_WORD_RE = re.compile(r"[\u0561-\u0587]+")                      # lowercase Armenian letters (ա-և)


def normalize(text):
    #Normalize Armenian text
    text = unicodedata.normalize("NFKC", text)    # ligatures ﬓ,ﬔ,... -> separate letters
    text = text.replace("եւ", "և")                # old spelling -> unified ligature
    text = text.replace("\ufeff", " ").replace("\r", "\n")
    text = text.lower()                           # Armenian capitals -> lowercase
    return text


def clean(text):
    # Dates/times and numbers are removed (before punctuation handling).
    text = DATE_RE.sub(" ", text)
    text = TIME_RE.sub(" ", text)
    text = NUM_RE.sub(" ", text)
    return text


def text_to_sentences(text):
    # Text -> list of sentences, each sentence is a list of tokens.
    text = clean(normalize(text))
    sentences = []
    for sent in SENT_SPLIT_RE.split(text):
        tokens = ARM_WORD_RE.findall(sent)        # punctuation, Latin chars, symbols dropped
        if len(tokens) >= 2:
            sentences.append(tokens)
    return sentences


def read_corpus(train_dir, limit=None):
    sentences = []
    n_files = 0
    for cat in CATEGORIES:
        cat_dir = os.path.join(train_dir, cat)
        if not os.path.isdir(cat_dir):
            print(f"Warning: folder '{cat_dir}' not found, skipping")
            continue
        files = sorted(f for f in os.listdir(cat_dir) if f.endswith(".txt"))
        if limit:
            files = files[:limit]
        for fname in files:
            path = os.path.join(cat_dir, fname)
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    sentences.extend(text_to_sentences(f.read()))
                n_files += 1
            except OSError as e:
                print(f"Error reading {path}: {e}")
    print(f"Files read: {n_files}, sentences: {len(sentences)}")
    return sentences


BASE = os.path.dirname(os.path.abspath(__file__))   # paths are relative to the script's folder


def find_path(candidates, want_dir):
    # Return the first existing path among candidates (relative to the script's folder).
    for c in candidates:
        p = c if os.path.isabs(c) else os.path.join(BASE, c)
        if (os.path.isdir(p) if want_dir else os.path.isfile(p)):
            return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", default=None)
    ap.add_argument("--analogy", default=None)
    ap.add_argument("--out", default=os.path.join(BASE, "models", "armenian_w2v.model"))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--limit", type=int, default=None, help="max files per category (for quick tests)")
    args = ap.parse_args()

    if args.train_dir is None:
        args.train_dir = find_path(["ilur-news-corpus/train", "train"], True)
    if args.train_dir is None or not os.path.isdir(args.train_dir):
        raise SystemExit("Train folder not found. Extract ilur-news-corpus.7z next to this script.")
    if args.analogy is None:
        args.analogy = find_path(["word_analogy_task_hy.txt", "ilur-news-corpus/word_analogy_task_hy.txt"], False) or ""
    print(f"Train folder: {args.train_dir}")

    sentences = read_corpus(args.train_dir, args.limit)
    counts = Counter(w for s in sentences for w in s)
    print(f"Total tokens: {sum(counts.values())}, unique words: {len(counts)}, "
          f"words with freq >= {MIN_COUNT}: {sum(1 for c in counts.values() if c >= MIN_COUNT)}")

    model = Word2Vec(
        sentences=sentences,
        vector_size=VECTOR_SIZE,
        window=WINDOW,
        negative=NEGATIVE,
        epochs=args.epochs,
        min_count=MIN_COUNT,
        sg=SG,                 # Skip-gram
        hs=0,                  # negative sampling instead of hierarchical softmax
        workers=os.cpu_count() or 4,
        seed=42,
    )
    print(f"Vocabulary size: {len(model.wv)}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    model.save(args.out)
    model.wv.save(args.out.replace(".model", ".kv"))
    print(f"Model saved to {args.out}")

    # Similar words demo
    for w in ["երևան", "ֆուտբոլ", "կառավարություն", "տնտեսություն", "վթար"]:
        if w in model.wv:
            sims = ", ".join(f"{x} ({s:.2f})" for x, s in model.wv.most_similar(w, topn=5))
            print(f"{w}: {sims}")
        else:
            print(f"{w}: not in vocabulary")

    # Word analogy evaluation
    if os.path.exists(args.analogy):
        score, sections = model.wv.evaluate_word_analogies(args.analogy, case_insensitive=True)
        print(f"\nWord analogy accuracy: {score:.4f}")
        for sec in sections:
            total = len(sec["correct"]) + len(sec["incorrect"])
            if total:
                print(f"  {sec['section']:35s} {len(sec['correct'])}/{total}")
    else:
        print(f"Analogy file '{args.analogy}' not found, skipping evaluation")


if __name__ == "__main__":
    main()

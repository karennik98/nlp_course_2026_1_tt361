import argparse
import os
import time
from collections import Counter

import numpy as np
from gensim.models import FastText, KeyedVectors, Word2Vec

# Preprocessing and corpus reading are reused from the previous assignment,
# so that all three models are trained on exactly the same data.
from armenian_word2vec import BASE, MIN_COUNT, find_path, read_corpus

VECTOR_SIZE = 300
WINDOW = 5
NEGATIVE = 15          # Word2Vec / FastText
EPOCHS = 20
GLOVE_LR = 0.05
OUT_DIR = os.path.join(BASE, "models")

# Experiment words (Armenian)
# 1. OOV: not in the corpus (or rarer than min_count), so Word2Vec / GloVe have no vector
OOV_WORDS = ["ուսուցանել", "ուսուցիչը", "կառավարչական", "վերընտրություն", "գեղեցիկը"]
# 2. Rare word vs. its common related word
RARE_PAIRS = [("ուսուցում", "ուսուցիչ"), ("անարդար", "արդար"), ("արագորեն", "արագ")]
# 3. Morphological families: ընտրել / ընտրություն / ընտրող / ընտրված ; խաղալ / խաղ / խաղացող / խաղային
FAMILY_QUERIES = ["ընտրություն", "խաղացող"]
# 4. Analogies a : b = c : ?   (expected answer in the last position)
ANALOGIES = [("երկիր", "երկրներ", "քաղաք", "քաղաքներ"),
             ("ընտրող", "ընտրողներ", "խաղացող", "խաղացողներ")]

REPORT = []


def log(*args):
    line = " ".join(str(a) for a in args)
    print(line)
    REPORT.append(line)

# GloVe
def build_cooccurrence(sentences, word2id, window):
    #Co-occurrence counts weighted by 1/distance (as in the GloVe paper)
    V = len(word2id)
    tokens = np.concatenate([np.array([word2id[w] for w in s], dtype=np.int64) for s in sentences])
    sid = np.concatenate([np.full(len(s), k, dtype=np.int64) for k, s in enumerate(sentences)])
    keys, vals = [], []
    for d in range(1, window + 1):
        same = sid[:-d] == sid[d:]
        a, b = tokens[:-d][same], tokens[d:][same]
        w = np.full(len(a), 1.0 / d)
        keys += [a * V + b, b * V + a]
        vals += [w, w]
    keys = np.concatenate(keys)
    vals = np.concatenate(vals)
    uniq, inv = np.unique(keys, return_inverse=True)
    x = np.bincount(inv, weights=vals)
    return uniq // V, uniq % V, x


def train_glove_numpy(sentences, word2id, dim, window, lr, epochs, x_max=100.0, alpha=0.75,
                      batch=10000, seed=42):
    #GloVe (AdaGrad, mini-batch) in NumPy. Used when glove_python is not installed
    from scipy.sparse import csr_matrix
    rng = np.random.default_rng(seed)
    V = len(word2id)
    I, J, X = build_cooccurrence(sentences, word2id, window)
    logX = np.log(X)
    fX = np.minimum(1.0, (X / x_max) ** alpha)
    n = len(X)
    print(f"  GloVe: vocab={V}, non-zero co-occurrences={n}")

    W = (rng.random((V, dim)) - 0.5) / 10
    Wc = (rng.random((V, dim)) - 0.5) / 10
    b, bc = np.zeros(V), np.zeros(V)
    hW, hWc = np.ones((V, dim)), np.ones((V, dim))
    hb, hbc = np.ones(V), np.ones(V)

    def agg(idx, grad):
        u, inv = np.unique(idx, return_inverse=True)
        S = csr_matrix((np.ones(len(idx)), (inv, np.arange(len(idx)))), shape=(len(u), len(idx)))
        return u, S @ grad

    for ep in range(epochs):
        perm = rng.permutation(n)
        total = 0.0
        for s in range(0, n, batch):
            p = perm[s:s + batch]
            i, j = I[p], J[p]
            wi, wj = W[i], Wc[j]
            diff = (wi * wj).sum(1) + b[i] + bc[j] - logX[p]
            fd = fX[p] * diff
            total += 0.5 * (fX[p] * diff * diff).sum()
            for idx, grad, P, H in ((i, fd[:, None] * wj, W, hW), (j, fd[:, None] * wi, Wc, hWc)):
                u, g = agg(idx, grad)
                H[u] += g * g
                P[u] -= lr * g / np.sqrt(H[u])
            for idx, B, HB in ((i, b, hb), (j, bc, hbc)):
                u, g = agg(idx, fd[:, None])
                g = g[:, 0]
                HB[u] += g * g
                B[u] -= lr * g / np.sqrt(HB[u])
        print(f"  GloVe epoch {ep + 1}/{epochs}  loss={total / n:.5f}")
    vec = W + Wc       # sum of word and context vectors (as in the GloVe paper)
    return vec - vec.mean(axis=0, keepdims=True)   # remove the common direction


def train_glove(sentences, epochs):
    # same rare-word rule as Word2Vec/FastText: drop words with frequency < MIN_COUNT
    freq = Counter(w for s in sentences for w in s)
    sents = [[w for w in s if freq[w] >= MIN_COUNT] for s in sentences]
    sents = [s for s in sents if len(s) >= 2]
    words = sorted({w for s in sents for w in s})
    word2id = {w: i for i, w in enumerate(words)}
    try:
        from glove import Corpus, Glove  # type: ignore  # glove_python (optional)
        print("  Using glove_python")
        corpus = Corpus()
        corpus.fit(sents, window=WINDOW)
        g = Glove(no_components=VECTOR_SIZE, learning_rate=GLOVE_LR)
        g.fit(corpus.matrix, epochs=epochs, no_threads=os.cpu_count() or 1, verbose=False)
        g.add_dictionary(corpus.dictionary)
        words = sorted(g.dictionary, key=g.dictionary.get)
        vectors = g.word_vectors
    except ImportError:
        print("  glove_python is not installed -> using the built-in NumPy GloVe implementation")
        vectors = train_glove_numpy(sents, word2id, VECTOR_SIZE, WINDOW, GLOVE_LR, epochs)
    kv = KeyedVectors(VECTOR_SIZE)
    kv.add_vectors(words, vectors)
    return kv

# Experiments
def top_n(kv, word, n=5):
    return ", ".join(f"{w} ({s:.2f})" for w, s in kv.most_similar(word, topn=n))


def exp1(models, freq):
    log("\n" + "=" * 70 + "\nExperiment 1: OOV words\n" + "=" * 70)
    for w in OOV_WORDS:
        log(f"\n'{w}'  (frequency in corpus: {freq.get(w, 0)})")
        for name, kv in models.items():
            if w in kv.key_to_index:
                log(f"  {name:9s}: in vocabulary -> {top_n(kv, w, 3)}")
            elif name == "FastText":
                log(f"  {name:9s}: vector built from subwords -> {top_n(kv, w, 3)}")
            else:
                log(f"  {name:9s}: NO vector (word not in vocabulary)")


def exp2(models, freq):
    log("\n" + "=" * 70 + "\nExperiment 2: Rare words (cosine similarity)\n" + "=" * 70)
    log(f"{'pair (freq)':44s}" + "".join(f"{n:>11s}" for n in models))
    for a, b in RARE_PAIRS:
        row = f"({a}, {b}) ({freq.get(a, 0)}/{freq.get(b, 0)})".ljust(44)
        for kv in models.values():
            try:
                row += f"{kv.similarity(a, b):11.4f}"
            except KeyError:
                row += f"{'n/a':>11s}"
        log(row)


def exp3(models):
    log("\n" + "=" * 70 + "\nExperiment 3: Morphological relationships (top-5 similar words)\n" + "=" * 70)
    for q in FAMILY_QUERIES:
        log(f"\n'{q}'")
        for name, kv in models.items():
            try:
                log(f"  {name:9s}: {top_n(kv, q)}")
            except KeyError:
                log(f"  {name:9s}: n/a")


def exp4(models):
    log("\n" + "=" * 70 + "\nExperiment 4: Morphological analogies (a : b = c : ?)\n" + "=" * 70)
    for a, b, c, expected in ANALOGIES:
        log(f"\n{a} : {b} = {c} : ?   (expected: {expected})")
        for name, kv in models.items():
            try:
                res = kv.most_similar(positive=[b, c], negative=[a], topn=5)
                mark = "correct" if res[0][0] == expected else (
                    "in top-5" if expected in [w for w, _ in res] else "wrong")
                log(f"  {name:9s}: " + ", ".join(f"{w} ({s:.2f})" for w, s in res[:3]) + f"   [{mark}]")
            except KeyError as e:
                log(f"  {name:9s}: n/a ({e})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", default=None)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--limit", type=int, default=None, help="max files per category (quick test)")
    args = ap.parse_args()

    train_dir = args.train_dir or find_path(["ilur-news-corpus/train", "train"], True)
    if not train_dir:
        raise SystemExit("Train folder not found. Extract ilur-news-corpus.7z next to the scripts.")

    sentences = read_corpus(train_dir, args.limit)
    freq = Counter(w for s in sentences for w in s)
    os.makedirs(OUT_DIR, exist_ok=True)
    workers = os.cpu_count() or 1
    t = time.time()

    w2v_path = os.path.join(OUT_DIR, "armenian_w2v.model")
    if os.path.exists(w2v_path) and args.limit is None and args.epochs == EPOCHS:
        print("Loading Word2Vec from the previous assignment ...")
        w2v = Word2Vec.load(w2v_path)
    else:
        print("Training Word2Vec ...")
        w2v = Word2Vec(sentences, vector_size=VECTOR_SIZE, window=WINDOW, negative=NEGATIVE,
                       epochs=args.epochs, min_count=MIN_COUNT, sg=1, hs=0,
                       workers=workers, seed=42)
        w2v.save(os.path.join(OUT_DIR, "armenian_w2v_compare.model"))

    print("Training FastText (slower than Word2Vec) ...")
    ft = FastText(sentences, vector_size=VECTOR_SIZE, window=WINDOW, negative=NEGATIVE,
                  epochs=args.epochs, min_count=MIN_COUNT, sg=1, hs=0,
                  workers=workers, seed=42)
    ft.save(os.path.join(OUT_DIR, "armenian_fasttext.model"))

    print("Training GloVe ...")
    glove_kv = train_glove(sentences, args.epochs)
    glove_kv.save_word2vec_format(os.path.join(OUT_DIR, "armenian_glove.txt"))   # save for later evaluation
    print(f"Training finished in {time.time() - t:.0f} s. Models saved to '{OUT_DIR}'")

    models = {"Word2Vec": w2v.wv, "FastText": ft.wv, "GloVe": glove_kv}
    log("\nVocabulary sizes: " + ", ".join(f"{n}={len(kv.key_to_index)}" for n, kv in models.items()))
    exp1(models, freq)
    exp2(models, freq)
    exp3(models)
    exp4(models)

    out = os.path.join(BASE, "results_armenian.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(REPORT))
    print(f"\nResults also saved to {out}")


if __name__ == "__main__":
    main()

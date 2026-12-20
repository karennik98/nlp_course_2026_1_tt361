
import sys
import nltk
import numpy as np

from pathlib import Path
from collections import Counter
from nltk.corpus import brown
from gensim.models import Word2Vec, FastText, KeyedVectors

sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).resolve().parent

VECTOR_SIZE = 100
WINDOW = 5
EPOCHS = 10
LEARNING_RATE = 0.05
SEED = 42


# ==========================================
# 1. DATA PREPARATION
# ==========================================

print("=" * 60)
print("WORD2VEC vs FASTTEXT vs GLOVE")
print("=" * 60)

nltk.download("brown", quiet=True)

sentences = [
    [word.lower() for word in sentence if word.isalpha()]
    for sentence in brown.sents()
]

sentences = [s for s in sentences if s]

print("Brown corpus sentences:", len(sentences))

# Add extra sentences

with open(
    BASE_DIR / "extra_sentences.txt",
    encoding="utf-8"
) as f:

    for line in f:

        words = [
            word.lower()
            for word in nltk.wordpunct_tokenize(line)
            if word.isalpha()
        ]

        if words:
            sentences.append(words)

word_counts = Counter(
    word
    for sentence in sentences
    for word in sentence
)

print("Total sentences:", len(sentences))
print("Total words:", sum(word_counts.values()))
print("Unique words:", len(word_counts))


# ==========================================
# 2. TRAIN WORD2VEC
# ==========================================

print("\nTraining Word2Vec...")

word2vec = Word2Vec(
    sentences=sentences,
    vector_size=VECTOR_SIZE,
    window=WINDOW,
    min_count=1,
    epochs=EPOCHS,
    sg=1,
    workers=4,
    seed=SEED
)

word2vec.save(
    str(BASE_DIR / "word2vec.model")
)

print("Word2Vec completed!")
print("Vocabulary size:", len(word2vec.wv))


# ==========================================
# 3. TRAIN FASTTEXT
# ==========================================

print("\nTraining FastText...")

fasttext = FastText(
    sentences=sentences,
    vector_size=VECTOR_SIZE,
    window=WINDOW,
    min_count=1,
    epochs=EPOCHS,
    sg=1,
    min_n=3,
    max_n=6,
    bucket=100000,
    workers=4,
    seed=SEED
)

fasttext.save(
    str(BASE_DIR / "fasttext.model")
)

print("FastText completed!")
print("Vocabulary size:", len(fasttext.wv))


# ==========================================
# 4. BUILD GLOVE CO-OCCURRENCE MATRIX
# ==========================================

print("\nBuilding GloVe co-occurrence matrix...")

vocabulary = list(word_counts.keys())

word_to_id = {
    word: i
    for i, word in enumerate(vocabulary)
}

vocab_size = len(vocabulary)

cooccurrence = Counter()

for sentence in sentences:

    ids = [word_to_id[word] for word in sentence]

    for i, word_id in enumerate(ids):

        for j in range(max(0, i - WINDOW), i):

            context_id = ids[j]

            weight = 1.0 / (i - j)

            cooccurrence[word_id, context_id] += weight
            cooccurrence[context_id, word_id] += weight

print("Matrix shape:", (vocab_size, vocab_size))
print("Non-zero entries:", len(cooccurrence))

pairs = np.array(
    list(cooccurrence.keys()),
    dtype=np.int32
)

counts = np.fromiter(
    cooccurrence.values(),
    dtype=np.float32,
    count=len(cooccurrence)
)

del cooccurrence

log_counts = np.log(counts)

weights = np.minimum(
    (counts / 100) ** 0.75,
    1.0
)


# ==========================================
# 5. INITIALIZE GLOVE PARAMETERS
# ==========================================

rng = np.random.default_rng(SEED)

W = rng.uniform(
    -0.005,
    0.005,
    (vocab_size, VECTOR_SIZE)
).astype(np.float32)

C = rng.uniform(
    -0.005,
    0.005,
    (vocab_size, VECTOR_SIZE)
).astype(np.float32)

b = np.zeros(vocab_size, dtype=np.float32)
cb = np.zeros(vocab_size, dtype=np.float32)

# AdaGrad accumulators

GW = np.ones_like(W)
GC = np.ones_like(C)
Gb = np.ones_like(b)
Gcb = np.ones_like(cb)


def update(params, accumulator, ids, gradients):

    unique_ids, inverse = np.unique(
        ids,
        return_inverse=True
    )

    grad = np.zeros(
        (len(unique_ids),) + params.shape[1:],
        dtype=np.float32
    )

    np.add.at(grad, inverse, gradients)

    accumulator[unique_ids] += grad ** 2

    params[unique_ids] -= (
        LEARNING_RATE * grad /
        np.sqrt(accumulator[unique_ids])
    )


# ==========================================
# 6. TRAIN GLOVE
# ==========================================

print("\nTraining GloVe...")

batch_size = 4096

for epoch in range(EPOCHS):

    total_loss = 0.0

    indices = rng.permutation(len(pairs))

    for start in range(0, len(pairs), batch_size):

        batch = indices[start:start + batch_size]

        i = pairs[batch, 0]
        j = pairs[batch, 1]

        wi = W[i]
        cj = C[j]

        prediction = (
            np.sum(wi * cj, axis=1)
            + b[i]
            + cb[j]
        )

        error = prediction - log_counts[batch]

        weighted_error = weights[batch] * error

        total_loss += np.sum(
            weights[batch] * error ** 2
        )

        gradient = 2 * weighted_error

        grad_w = gradient[:, None] * cj
        grad_c = gradient[:, None] * wi

        update(W, GW, i, grad_w)
        update(C, GC, j, grad_c)
        update(b, Gb, i, gradient)
        update(cb, Gcb, j, gradient)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Loss: {total_loss / len(pairs):.6f}"
    )


# Final GloVe embeddings

glove_vectors = KeyedVectors(
    vector_size=VECTOR_SIZE
)

glove_vectors.add_vectors(
    vocabulary,
    W + C
)

glove_vectors.save(
    str(BASE_DIR / "glove_vectors.kv")
)

print("GloVe training completed!")
print("GloVe embeddings saved!")


models = {
    "Word2Vec": word2vec.wv,
    "FastText": fasttext.wv,
    "GloVe": glove_vectors
}


# ==========================================
# 7. EXPERIMENT 1: OOV WORDS
# ==========================================

print("\n" + "=" * 60)
print("EXPERIMENT 1: OOV WORDS")
print("=" * 60)

oov_words = [
    "teachable",
    "unteacher",
    "supercomputer",
    "miscomputation",
    "unnaturally"
]

for word in oov_words:

    print(f"\nWord: {word}")
    print("Frequency:", word_counts[word])

    for name, model in models.items():

        try:

            vector = model.get_vector(word)

            if word in model.key_to_index:
                status = "In vocabulary"
            else:
                status = "OOV vector generated"

            print(
                f"{name}: {status}, "
                f"shape={vector.shape}"
            )

        except KeyError:

            print(f"{name}: No vector")


# ==========================================
# 8. EXPERIMENT 2: RARE WORDS
# ==========================================

print("\n" + "=" * 60)
print("EXPERIMENT 2: RARE WORDS")
print("=" * 60)

rare_pairs = [
    ("unteachable", "teacher"),
    ("recomputation", "computation"),
    ("unnaturalness", "natural")
]

for word1, word2 in rare_pairs:

    print(f"\n{word1} - {word2}")

    print(
        "Frequencies:",
        word_counts[word1],
        word_counts[word2]
    )

    for name, model in models.items():

        try:

            score = model.similarity(word1, word2)

            print(f"{name}: {score:.4f}")

        except KeyError:

            print(f"{name}: Word not found")


# ==========================================
# 9. EXPERIMENT 3: MORPHOLOGY
# ==========================================

print("\n" + "=" * 60)
print("EXPERIMENT 3: MORPHOLOGICAL RELATIONSHIPS")
print("=" * 60)

for word in ["teaching", "computation"]:

    print(f"\nTarget word: {word}")

    for name, model in models.items():

        print(f"\n{name}:")

        try:

            similar_words = model.most_similar(
                word,
                topn=5
            )

            for similar_word, score in similar_words:

                print(f"{similar_word}: {score:.4f}")

        except KeyError:

            print("Word not found")


# ==========================================
# 10. EXPERIMENT 4: ANALOGIES
# ==========================================

print("\n" + "=" * 60)
print("EXPERIMENT 4: MORPHOLOGICAL ANALOGIES")
print("=" * 60)

analogies = [
    ("teacher", "teaching", "computer"),
    ("natural", "naturally", "quick")
]

for a, b, c in analogies:

    print(f"\n{a} : {b} = {c} : ?")

    for name, model in models.items():

        print(f"\n{name}:")

        try:

            results = model.most_similar(
                positive=[b, c],
                negative=[a],
                topn=5
            )

            for word, score in results:

                print(f"{word}: {score:.4f}")

        except KeyError:

            print("Required word not found")


print("\n" + "=" * 60)
print("LAB COMPLETED SUCCESSFULLY!")
print("=" * 60)

from collections import Counter
import numpy as np

VECTOR_SIZE = 5
WINDOW = 1
EPOCHS = 20
LEARNING_RATE = 0.05
SEED = 42

sentences = (
    [['teaching', 'teacher']] * 20
    + [['teaching', 'school']] * 5
    + [['football', 'stadium']] * 20
)
word_counts = Counter(word for sentence in sentences for word in sentence)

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

for word in ('teaching', 'teacher', 'football'):
    print(word, 'W norm:', np.linalg.norm(W[word_to_id[word]]))

vectors = W + C
for other in ('teacher', 'school', 'football'):
    a = vectors[word_to_id['teaching']]
    b = vectors[word_to_id[other]]
    score = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    print(f'teaching / {other}: {score:.4f}')


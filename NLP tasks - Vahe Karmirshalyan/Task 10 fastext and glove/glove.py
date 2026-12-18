"""
glove.py - a small GloVe implementation in NumPy (Pennington et al., 2014).

The packages glove_python / glove_python_binary do not install on Python 3.11 under Windows
(no prebuilt package, and building them needs a C++ compiler), so GloVe is written here.
It follows the same algorithm as glove_python:

    1. Co-occurrence matrix X: X[i, j] = how often word j appears within `window` words of word i.
       A neighbour at distance d adds 1/d, so closer words count more.
    2. Training: find word vectors w, context vectors c and biases b so that
           w_i . c_j + b_i + b_j  ~  log X[i, j]
       for every pair with X[i, j] > 0. The loss is the weighted squared error
           f(X[i, j]) * (w_i . c_j + b_i + b_j - log X[i, j])^2,   f(x) = min(1, (x / x_max)^0.75)
       so very frequent pairs ("of the") do not dominate. It is minimised with AdaGrad.
    3. The final vector of a word is w + c (as in the GloVe paper).

Pairs are processed in shuffled mini-batches; gradients of the same word inside a batch are summed.
"""

import time

import numpy as np
from scipy import sparse

X_MAX = 100         # pairs seen at least this often get the full weight 1
ALPHA = 0.75        # exponent of the weighting function f
BATCH_SIZE = 20_000


def build_vocab(sentences, min_count):
    """Words seen at least min_count times, most frequent first, and a word -> id map."""
    counts = {}
    for sentence in sentences:
        for word in sentence:
            counts[word] = counts.get(word, 0) + 1
    words = sorted((w for w, c in counts.items() if c >= min_count), key=lambda w: -counts[w])
    return words, {w: i for i, w in enumerate(words)}


def build_cooccurrence(sentences, word_to_id, window):
    """Sparse symmetric co-occurrence matrix: a neighbour at distance d adds 1/d."""
    sentences = [[word_to_id[w] for w in s if w in word_to_id] for s in sentences]
    ids = np.fromiter((i for s in sentences for i in s), dtype=np.int64)
    sentence_of = np.repeat(np.arange(len(sentences)), [len(s) for s in sentences])

    rows, cols, values = [], [], []
    for d in range(1, window + 1):
        same = sentence_of[:-d] == sentence_of[d:]     # both words in the same sentence
        left, right = ids[:-d][same], ids[d:][same]
        weight = np.full(len(left), 1.0 / d)
        rows += [left, right]                          # both directions: X is symmetric
        cols += [right, left]
        values += [weight, weight]

    size = len(word_to_id)
    matrix = sparse.coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(size, size))
    return matrix.tocsr().tocoo()                      # tocsr() adds up repeated pairs


def adagrad_step(params, grad_sums, rows, grads, learning_rate):
    """AdaGrad update of the given rows: each value gets its own step size lr / sqrt(sum of its squared gradients)."""
    params[rows] -= learning_rate * grads / np.sqrt(grad_sums[rows])
    grad_sums[rows] += grads ** 2


def sum_by_row(inverse, n_rows, values):
    """Adds up the gradient rows that belong to the same word: (batch, dim) -> (n_rows, dim)."""
    batch = len(inverse)
    summing = sparse.csr_matrix((np.ones(batch), (inverse, np.arange(batch))), shape=(n_rows, batch))
    return summing @ values


def train_glove(cooc, dim, epochs, learning_rate, seed):
    """Trains word and context vectors on the co-occurrence matrix; returns w + c, one row per word."""
    rng = np.random.default_rng(seed)
    size = cooc.shape[0]
    W = (rng.random((size, dim)) - 0.5) / dim          # word vectors
    C = (rng.random((size, dim)) - 0.5) / dim          # context vectors
    bw, bc = np.zeros(size), np.zeros(size)            # biases
    gW, gC, gbw, gbc = np.ones((size, dim)), np.ones((size, dim)), np.ones(size), np.ones(size)

    i_all, j_all = cooc.row, cooc.col
    log_x = np.log(cooc.data)
    weight = np.minimum(1.0, (cooc.data / X_MAX) ** ALPHA)

    for epoch in range(1, epochs + 1):
        start, total_loss = time.time(), 0.0
        order = rng.permutation(len(log_x))
        for begin in range(0, len(order), BATCH_SIZE):
            batch = order[begin:begin + BATCH_SIZE]
            i, j = i_all[batch], j_all[batch]

            diff = np.sum(W[i] * C[j], axis=1) + bw[i] + bc[j] - log_x[batch]
            total_loss += np.sum(weight[batch] * diff ** 2)
            g = weight[batch] * diff                   # common factor of all gradients

            ui, inv_i = np.unique(i, return_inverse=True)
            uj, inv_j = np.unique(j, return_inverse=True)
            grad_W = sum_by_row(inv_i, len(ui), g[:, None] * C[j])
            grad_C = sum_by_row(inv_j, len(uj), g[:, None] * W[i])

            adagrad_step(W, gW, ui, grad_W, learning_rate)
            adagrad_step(C, gC, uj, grad_C, learning_rate)
            adagrad_step(bw, gbw, ui, np.bincount(inv_i, weights=g), learning_rate)
            adagrad_step(bc, gbc, uj, np.bincount(inv_j, weights=g), learning_rate)

        print(f"  epoch {epoch:>2}: loss {total_loss / len(log_x):.4f}  ({time.time() - start:.0f} s)")

    return W + C

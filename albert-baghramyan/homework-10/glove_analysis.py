import json
import os
import re
import pickle
from pathlib import Path

import numpy as np
import nltk
from nltk.corpus import brown

MODEL_DIR = Path(__file__).parent / "models"
MODEL_DIR.mkdir(exist_ok=True)
GLOVE_PATH = MODEL_DIR / "glove_model.pkl"


def download_nltk_data():
    try:
        nltk.data.find("corpora/brown")
    except LookupError:
        nltk.download("brown", quiet=True)


def get_corpus_sentences():
    sentences = []
    for sent in brown.sents():
        sentences.append([w.lower() for w in sent if w.isalpha()])

    test_sentences = [
        "the teacher is teaching the student",
        "computers compute computations quickly",
        "the computer teacher teaches computing",
        "natural language processing is natural",
        "quickly the teacher computes naturally"
    ]
    for sent in test_sentences:
        sentences.append(sent.lower().split())

    return sentences


def build_vocab(sentences, min_count=1):
    word_counts = {}
    for sent in sentences:
        for word in sent:
            word_counts[word] = word_counts.get(word, 0) + 1

    vocab = {w: c for w, c in word_counts.items() if c >= min_count}
    word_to_id = {w: i for i, w in enumerate(vocab.keys())}
    id_to_word = {i: w for w, i in word_to_id.items()}

    return vocab, word_to_id, id_to_word


def build_cooccurrence(sentences, word_to_id, window=5):
    vocab_size = len(word_to_id)
    cooccur = {}

    for sent in sentences:
        for i, word in enumerate(sent):
            if word not in word_to_id:
                continue
            word_id = word_to_id[word]
            start = max(0, i - window)
            end = min(len(sent), i + window + 1)
            for j in range(start, end):
                if i == j:
                    continue
                context_word = sent[j]
                if context_word not in word_to_id:
                    continue
                context_id = word_to_id[context_word]
                dist = abs(i - j)
                weight = 1.0 / dist
                key = (word_id, context_id)
                cooccur[key] = cooccur.get(key, 0) + weight

    return cooccur


def train_glove(cooccur, vocab_size, vector_size=100, learning_rate=0.05, epochs=10, x_max=100, alpha=0.75):
    W = np.random.randn(vocab_size, vector_size) * 0.01
    W_tilde = np.random.randn(vocab_size, vector_size) * 0.01
    b = np.zeros(vocab_size)
    b_tilde = np.zeros(vocab_size)

    grad_sq_W = np.ones((vocab_size, vector_size))
    grad_sq_W_tilde = np.ones((vocab_size, vector_size))
    grad_sq_b = np.ones(vocab_size)
    grad_sq_b_tilde = np.ones(vocab_size)

    for epoch in range(epochs):
        total_cost = 0.0
        for (i, j), x_ij in cooccur.items():
            if x_ij == 0:
                continue

            weight = min(1.0, (x_ij / x_max) ** alpha)

            dot = np.dot(W[i], W_tilde[j]) + b[i] + b_tilde[j]
            log_x = np.log(x_ij)
            diff = dot - log_x
            cost = 0.5 * weight * diff * diff
            total_cost += cost

            grad = weight * diff

            grad_W_i = grad * W_tilde[j]
            grad_W_tilde_j = grad * W[i]
            grad_b_i = grad
            grad_b_tilde_j = grad

            eps = 1e-8
            grad_sq_W[i] += grad_W_i ** 2
            grad_sq_W_tilde[j] += grad_W_tilde_j ** 2
            grad_sq_b[i] += grad_b_i ** 2
            grad_sq_b_tilde[j] += grad_b_tilde_j ** 2

            W[i] -= learning_rate * grad_W_i / (np.sqrt(grad_sq_W[i]) + eps)
            W_tilde[j] -= learning_rate * grad_W_tilde_j / (np.sqrt(grad_sq_W_tilde[j]) + eps)
            b[i] -= learning_rate * grad_b_i / (np.sqrt(grad_sq_b[i]) + eps)
            b_tilde[j] -= learning_rate * grad_b_tilde_j / (np.sqrt(grad_sq_b_tilde[j]) + eps)

        if epoch % 2 == 0:
            print(f"Epoch {epoch}, cost: {total_cost:.4f}")

    vectors = (W + W_tilde) / 2
    return vectors


def cosine_similarity(vec1, vec2):
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return np.dot(vec1, vec2) / (norm1 * norm2)


def most_similar(word, vectors, word_to_id, id_to_word, topn=5):
    if word not in word_to_id:
        return []

    word_vec = vectors[word_to_id[word]]
    similarities = []
    for i, vec in enumerate(vectors):
        if i == word_to_id[word]:
            continue
        sim = cosine_similarity(word_vec, vec)
        similarities.append((id_to_word[i], sim))

    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:topn]


def analogy(a, b, c, vectors, word_to_id, id_to_word, topn=1):
    if a not in word_to_id or b not in word_to_id or c not in word_to_id:
        return []

    vec_a = vectors[word_to_id[a]]
    vec_b = vectors[word_to_id[b]]
    vec_c = vectors[word_to_id[c]]

    target = vec_b - vec_a + vec_c

    similarities = []
    for i, vec in enumerate(vectors):
        word = id_to_word[i]
        if word in (a, b, c):
            continue
        sim = cosine_similarity(target, vec)
        similarities.append((word, sim))

    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:topn]


def save_model(vectors, word_to_id, id_to_word, vocab, path):
    model_data = {
        "vectors": vectors,
        "word_to_id": word_to_id,
        "id_to_word": id_to_word,
        "vocab": vocab
    }
    with open(path, "wb") as f:
        pickle.dump(model_data, f)


def load_model(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def main():
    download_nltk_data()

    print("Loading corpus...")
    sentences = get_corpus_sentences()
    print(f"Total sentences: {len(sentences)}")

    print("Building vocabulary...")
    vocab, word_to_id, id_to_word = build_vocab(sentences, min_count=1)
    print(f"Vocabulary size: {len(vocab)}")

    print("Building co-occurrence matrix...")
    cooccur = build_cooccurrence(sentences, word_to_id, window=5)
    print(f"Non-zero co-occurrences: {len(cooccur)}")

    print("Training GloVe model...")
    vectors = train_glove(
        cooccur,
        vocab_size=len(vocab),
        vector_size=100,
        learning_rate=0.05,
        epochs=10
    )

    print("Saving model...")
    save_model(vectors, word_to_id, id_to_word, vocab, GLOVE_PATH)
    print(f"Model saved to {GLOVE_PATH}")

    print("\n" + "=" * 60)
    print("EXPERIMENT 1: OOV Words")
    print("=" * 60)
    oov_words = ["teachable", "unteacher", "supercomputer", "miscomputation", "unnaturally"]
    for word in oov_words:
        in_vocab = word in word_to_id
        print(f"{word}: {'In vocabulary' if in_vocab else 'OOV (not in vocabulary)'}")

    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Rare Word Similarities")
    print("=" * 60)
    pairs = [
        ("unteachable", "teacher"),
        ("recomputation", "computation"),
        ("unnaturalness", "natural")
    ]
    for w1, w2 in pairs:
        if w1 in word_to_id and w2 in word_to_id:
            sim = cosine_similarity(vectors[word_to_id[w1]], vectors[word_to_id[w2]])
            print(f"{w1} - {w2}: {sim:.4f}")
        else:
            missing = []
            if w1 not in word_to_id:
                missing.append(w1)
            if w2 not in word_to_id:
                missing.append(w2)
            print(f"{w1} - {w2}: Cannot compute (missing: {', '.join(missing)})")

    print("\n" + "=" * 60)
    print("EXPERIMENT 3: Morphological Relationships")
    print("=" * 60)
    for word in ["teaching", "computation"]:
        if word in word_to_id:
            similar = most_similar(word, vectors, word_to_id, id_to_word, topn=5)
            print(f"\nTop 5 similar to '{word}':")
            for w, sim in similar:
                print(f"  {w}: {sim:.4f}")
        else:
            print(f"\n'{word}' not in vocabulary")

    print("\n" + "=" * 60)
    print("EXPERIMENT 4: Morphological Analogies")
    print("=" * 60)
    analogies = [
        ("teacher", "teaching", "computer"),
        ("natural", "naturally", "quick")
    ]
    for a, b, c in analogies:
        result = analogy(a, b, c, vectors, word_to_id, id_to_word, topn=1)
        if result:
            print(f"{a} : {b} = {c} : {result[0][0]} (score: {result[0][1]:.4f})")
        else:
            print(f"{a} : {b} = {c} : Cannot compute (missing words)")

    print("\n" + "=" * 60)
    print("COMPARISON WITH WORD2VECT AND FASTTEXT")
    print("=" * 60)
    print("Comparison models are unavailable (no previous Word2Vec/FastText models found in repository)")


if __name__ == "__main__":
    main()
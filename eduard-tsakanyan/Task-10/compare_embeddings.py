# Eduard Tsakanyan, TT361
# Lab 10: compare Word2Vec, FastText and GloVe
from collections import Counter
from pathlib import Path
import csv
import re
import numpy as np
import nltk
from nltk.corpus import brown
from gensim.models import Word2Vec, FastText, KeyedVectors

HERE = Path(__file__).resolve().parent
MODELS = HERE / 'models'
SIZE, WINDOW, EPOCHS = 100, 5, 10
SEED = 42

# Replacement groups: the original manually-added sentences were not supplied.
# The same sentences are used for all three models.
GROUPS = [
    ['A teacher can teach students new skills.',
     'Teaching takes practice and a teacher teaches every day.',
     'The students learn from their teacher.'],
    ['A computer can compute a result.',
     'The computer computed the answer using a computational method.',
     'The computation took several seconds.'],
    ['Nature is full of natural patterns.',
     'The quick runner moves quickly.',
     'A natural environment supports plants and animals.'],
    ['The unteachable student refused to learn.'],
    ['Recomputation was necessary after the calculation changed.'],
    ['The unnaturalness of the behavior surprised the observers.']
]

def get_sentences():
    nltk.download('brown', quiet=True)
    sentences = [[word.lower() for word in sentence if re.search(r'[a-zA-Z]', word)]
                 for sentence in brown.sents()]
    for group in GROUPS:
        sentences.extend(re.findall(r'[a-z]+', s.lower()) for s in group)
    return [s for s in sentences if s]

def as_vectors(words, matrix):
    kv = KeyedVectors(vector_size=SIZE)
    kv.add_vectors(words, np.asarray(matrix, dtype=np.float32))
    return kv

def glove_package(sentences):
    from glove import Corpus, Glove
    corpus = Corpus()
    corpus.fit(sentences, window=WINDOW)
    glove = Glove(no_components=SIZE, learning_rate=0.05, random_state=SEED)
    glove.fit(corpus.matrix, epochs=EPOCHS, no_threads=4, verbose=True)
    glove.add_dictionary(corpus.dictionary)
    glove.save(str(MODELS / 'glove.model'))
    words = sorted(corpus.dictionary, key=corpus.dictionary.get)
    return as_vectors(words, glove.word_vectors)

def glove_fallback(sentences):
    # Equivalent GloVe weighted least-squares objective, using PyTorch.
    # This runs when the older glove package cannot be installed/imported.
    import torch
    from torch import nn
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    vocabulary = list(dict.fromkeys(word for sentence in sentences for word in sentence))
    index = {word: i for i, word in enumerate(vocabulary)}
    n = len(index)
    pairs = Counter()
    for sentence in sentences:
        ids = [index[word] for word in sentence]
        for i, a in enumerate(ids):
            for j in range(i + 1, min(i + WINDOW + 1, len(ids))):
                b = ids[j]
                weight = 1.0 / (j - i)
                pairs[a*n + b] += weight
                pairs[b*n + a] += weight
    keys = np.fromiter(pairs.keys(), dtype=np.int64, count=len(pairs))
    counts = np.fromiter(pairs.values(), dtype=np.float32, count=len(pairs))
    del pairs
    left = torch.from_numpy(keys // n)
    right = torch.from_numpy(keys % n)
    x = torch.from_numpy(counts)
    word = nn.Embedding(n, SIZE, sparse=True)
    context = nn.Embedding(n, SIZE, sparse=True)
    wb = nn.Embedding(n, 1, sparse=True)
    cb = nn.Embedding(n, 1, sparse=True)
    for module in (word, context):
        nn.init.uniform_(module.weight, -0.5 / SIZE, 0.5 / SIZE)
    for module in (wb, cb):
        nn.init.zeros_(module.weight)
    parameters = [m.weight for m in (word, context, wb, cb)]
    optimizer = torch.optim.Adagrad(parameters, lr=0.05)
    for epoch in range(EPOCHS):
        order = torch.randperm(len(x))
        total = 0.0
        for batch in order.split(8192):
            i, j, count = left[batch], right[batch], x[batch]
            prediction = (word(i) * context(j)).sum(1) + wb(i).squeeze(1) + cb(j).squeeze(1)
            weight = torch.clamp((count / 100.0)**0.75, max=1.0)
            loss = (weight * (prediction - torch.log(count))**2).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f'GloVe epoch {epoch + 1}/{EPOCHS}: loss {total/len(x):.6f}')
    vectors = (word.weight + context.weight).detach().numpy()
    return as_vectors(vocabulary, vectors)

def train_models(sentences):
    common = dict(vector_size=SIZE, window=WINDOW, min_count=1, sg=1,
                  epochs=EPOCHS, workers=2, seed=SEED)
    MODELS.mkdir(exist_ok=True)
    w2v = Word2Vec(sentences=sentences, **common)
    ft = FastText(sentences=sentences, bucket=100000, **common)
    w2v.save(str(MODELS / 'word2vec.model'))
    ft.save(str(MODELS / 'fasttext.model'))
    try:
        gv = glove_package(sentences)
        backend = 'glove_python_binary / glove_python'
    except (ImportError, TypeError, AttributeError, OSError) as error:
        print('Original glove package unavailable:', error)
        print('Using equivalent PyTorch GloVe objective.')
        gv = glove_fallback(sentences)
        backend = 'PyTorch implementation of the GloVe objective'
    gv.save(str(MODELS / 'glove_vectors.kv'))
    print('GloVe backend:', backend)
    return {'Word2Vec': w2v.wv, 'FastText': ft.wv, 'GloVe': gv}

def try_vector(vectors, word):
    try:
        return vectors.get_vector(word)
    except KeyError:
        return None

def compare(models):
    rows = []
    def add(experiment, query, model, value):
        rows.append((experiment, query, model, value))
        print(f'{experiment:<16} {query:<38} {model:<9} {value}')

    for word in ['teachable', 'unteacher', 'supercomputer', 'miscomputation', 'unnaturally']:
        for name, kv in models.items():
            vector = try_vector(kv, word)
            in_vocab = word in kv.key_to_index
            result = 'in vocabulary' if in_vocab else ('OOV vector available' if vector is not None else 'OOV: no vector')
            add('OOV', word, name, result)
    for a, b in [('unteachable', 'teacher'), ('recomputation', 'computation'), ('unnaturalness', 'natural')]:
        for name, kv in models.items():
            try:
                result = f'{kv.similarity(a, b):.4f}'
            except KeyError:
                result = 'unavailable'
            add('Rare words', f'{a} / {b}', name, result)
    for word in ['teaching', 'computation']:
        for name, kv in models.items():
            try:
                result = ', '.join(f'{w} ({s:.4f})' for w, s in kv.most_similar(word, topn=5))
            except KeyError:
                result = 'unavailable'
            add('Top 5', word, name, result)
    for a, b, c in [('teacher', 'teaching', 'computer'), ('natural', 'naturally', 'quick')]:
        for name, kv in models.items():
            try:
                result = ', '.join(f'{w} ({s:.4f})' for w, s in kv.most_similar(
                    positive=[b, c], negative=[a], topn=5))
            except KeyError:
                result = 'unavailable'
            add('Analogy', f'{a}:{b} = {c}:?', name, result)
    with (HERE / 'comparison.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Experiment', 'Query', 'Model', 'Result'])
        writer.writerows(rows)

def main():
    sentences = get_sentences()
    print(f'Corpus: {len(sentences)} sentences')
    models = train_models(sentences)
    compare(models)

if __name__ == '__main__':
    main()

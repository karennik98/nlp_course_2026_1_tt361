# Eduard Tsakanyan, TT361
# Lab 9: custom Skip-gram implementation (alternative to Gensim)
import struct
import subprocess
import tempfile
from array import array
from collections import Counter
from pathlib import Path
import numpy as np
from train_word2vec import HERE, MODELS, extract, load_sentences, describe

def main():
    files, sentences = load_sentences(extract())
    describe(files, sentences)
    count = Counter(w for s in sentences for w in s)
    vocab = [w for w, n in count.items() if n >= 5]
    ids = {w: i for i, w in enumerate(vocab)}
    tokens = array('i')
    for sentence in sentences:
        tokens.extend(ids[w] for w in sentence if w in ids)
        tokens.append(-1)

    MODELS.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        corpus = folder / 'corpus.bin'
        executable = folder / 'sgns'
        vectors_path = folder / 'vectors.bin'
        with corpus.open('wb') as f:
            f.write(struct.pack('<II', len(vocab), len(tokens)))
            array('I', (count[w] for w in vocab)).tofile(f)
            tokens.tofile(f)
        subprocess.run(['cc', '-O3', '-ffast-math', str(HERE / 'sgns.c'),
                        '-o', str(executable), '-lm'], check=True)
        subprocess.run([str(executable), str(corpus), str(vectors_path)], check=True)
        vectors = np.fromfile(vectors_path, dtype=np.float32).reshape(len(vocab), 300)
    np.savez_compressed(MODELS / 'armenian_vectors.npz', words=np.array(vocab), vectors=vectors)
    # Standard binary Word2Vec format; can be loaded using Gensim KeyedVectors.
    with (MODELS / 'armenian_word2vec.bin').open('wb') as f:
        f.write(f'{len(vocab)} 300\n'.encode())
        for word, vector in zip(vocab, vectors):
            f.write(word.encode('utf-8') + b' ' + vector.astype('<f4').tobytes() + b'\n')
    norm = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    print(f'Trained vocabulary: {len(vocab)}')
    for word in ['հայաստան', 'քաղաք', 'տնտեսություն', 'մարզիկ', 'երեւան']:
        if word not in ids:
            continue
        k = ids[word]
        similarity = norm @ norm[k]
        order = np.argsort(similarity)[::-1]
        print(f'\n{word}:')
        for n in [i for i in order if i != k][:5]:
            print(f'  {vocab[n]}: {similarity[n]:.4f}')

if __name__ == '__main__':
    main()

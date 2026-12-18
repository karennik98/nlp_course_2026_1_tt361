# Lab 9 - Inspect the saved Armenian embeddings
# Eduard Tsakanyan, TT361

from pathlib import Path
import argparse
import numpy as np

FILE = Path(__file__).resolve().parent / 'models' / 'armenian_word2vec.bin'


def load_binary(path):
    vocabulary = []
    with path.open('rb') as stream:
        rows, dimensions = map(int, stream.readline().split())
        matrix = np.empty((rows, dimensions), dtype=np.float32)
        for i in range(rows):
            word = bytearray()
            while (character := stream.read(1)) != b' ':
                if not character:
                    raise EOFError('Unexpected end of model')
                word.extend(character)
            vocabulary.append(word.decode('utf-8'))
            matrix[i] = np.frombuffer(stream.read(4 * dimensions), dtype='<f4')
            if stream.read(1) != b'\n':
                raise ValueError('Invalid vector separator')
        if stream.read(1):
            raise ValueError('Unexpected extra data')
    return vocabulary, matrix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('words', nargs='*', default=['դպրոց', 'գիրք', 'ֆուտբոլ', 'հայաստան', 'քաղաք'])
    args = parser.parse_args()
    vocabulary, matrix = load_binary(FILE)
    indices = {w: i for i, w in enumerate(vocabulary)}
    assert np.isfinite(matrix).all()
    norm = np.linalg.norm(matrix, axis=1)
    assert (norm > 0).all()
    normalized = matrix / norm[:, None]
    print(f'Vocabulary: {len(vocabulary)} | Dimensions: {matrix.shape[1]}')
    for query in args.words:
        query = query.lower()
        if query not in indices:
            print(f'\n{query}: not in vocabulary')
            continue
        i = indices[query]
        scores = normalized @ normalized[i]
        scores[i] = -np.inf
        print(f'\n{query}:')
        for j in np.argsort(scores)[-5:][::-1]:
            print(f'  {vocabulary[j]}  {scores[j]:.4f}')


if __name__ == '__main__':
    main()

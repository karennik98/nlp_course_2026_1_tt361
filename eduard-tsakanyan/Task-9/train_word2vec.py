# Eduard Tsakanyan, TT361
# Lab 9: Armenian Word2Vec
import argparse
import re
import shutil
import subprocess
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = HERE / 'models'
ARCHIVE = HERE / 'ilur-news-corpus.7z'

def extract():
    root = HERE / 'data'
    train_dir = root / 'ilur-news-corpus' / 'train'
    if not train_dir.exists():
        root.mkdir(exist_ok=True)
        try:
            import py7zr
            with py7zr.SevenZipFile(ARCHIVE, mode='r') as archive:
                archive.extractall(path=root)
        except ImportError:
            if shutil.which('bsdtar'):
                subprocess.run(['bsdtar', '-xf', str(ARCHIVE), '-C', str(root)], check=True)
            else:
                raise RuntimeError('Install py7zr before extracting the archive.')
    if not train_dir.is_dir():
        raise FileNotFoundError(train_dir)
    return train_dir

def tokenize_article(text):
    text = unicodedata.normalize('NFKC', text).lower()
    # Sentence separators include the Armenian full stop.
    for sentence in re.split(r'[.!?։\n]+', text):
        words = re.findall(r'[\u0561-\u0587]+', sentence)
        if words:
            yield words

def load_sentences(train_dir):
    files = sorted(train_dir.rglob('*.txt'))
    sentences = []
    for path in files:
        text = path.read_text(encoding='utf-8-sig')
        sentences.extend(tokenize_article(text))
    return files, sentences

def describe(files, sentences):
    counts = Counter(word for sentence in sentences for word in sentence)
    print(f'Training documents: {len(files)}')
    print(f'Sentences: {len(sentences)}')
    print(f'Tokens: {sum(counts.values())}')
    print(f'Unique words before filtering: {len(counts)}')
    print(f'Words with frequency >= 5: {sum(n >= 5 for n in counts.values())}')

def train(sentences):
    from gensim.models import Word2Vec
    model = Word2Vec(sentences=sentences, vector_size=300, window=5, min_count=5,
                     sg=1, negative=15, epochs=20, workers=2, seed=42)
    MODELS.mkdir(exist_ok=True)
    model.save(str(MODELS / 'armenian_word2vec.model'))
    model.wv.save(str(MODELS / 'armenian_vectors.kv'))
    print(f'Trained vocabulary: {len(model.wv)}')
    return model

def examples(model):
    for word in ['հայաստան', 'քաղաք', 'տնտեսություն', 'մարզիկ', 'երեւան']:
        if word in model.wv:
            print(f'\n{word}:')
            for similar, score in model.wv.most_similar(word, topn=5):
                print(f'  {similar}: {score:.4f}')
        else:
            print(f'{word}: not in vocabulary')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stats-only', action='store_true')
    args = parser.parse_args()
    files, sentences = load_sentences(extract())
    describe(files, sentences)
    if not args.stats_only:
        model = train(sentences)
        examples(model)

if __name__ == '__main__':
    main()

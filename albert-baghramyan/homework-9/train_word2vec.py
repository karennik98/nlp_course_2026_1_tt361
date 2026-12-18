import re
import os
from pathlib import Path
from collections import Counter

from gensim.models import Word2Vec

CORPUS_DIR = Path(__file__).parent / "ilur-news-corpus"
MODEL_DIR = Path(__file__).parent / "models"
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "word2vec_armenian.model"

ARMENIAN_PUNCTUATION = "։՝՜՛՞՟«»„”()[]{}"
ALL_PUNCTUATION = ARMENIAN_PUNCTUATION + r"""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""


def clean_text(text):
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\b\d{1,2}[./]\d{1,2}[./]\d{2,4}\b", " ", text)
    text = re.sub(r"\b\d{1,2}:\d{2}\b", " ", text)
    for p in ALL_PUNCTUATION:
        text = text.replace(p, " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize_sentences(text):
    sentences = re.split(r"[.!?։]+", text)
    tokenized = []
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        words = sent.split()
        if words:
            tokenized.append(words)
    return tokenized


def main():
    categories = ["accidents", "culture", "economy", "politics", "society", "sport", "weather"]
    all_tokens = []
    total_files = 0

    print("Reading and preprocessing files...")
    for split in ["train", "test"]:
        for cat in categories:
            cat_dir = CORPUS_DIR / split / cat
            if not cat_dir.exists():
                continue
            for txt_file in cat_dir.glob("*.txt"):
                try:
                    with open(txt_file, "r", encoding="utf-8") as f:
                        text = f.read()
                except UnicodeDecodeError:
                    continue
                cleaned = clean_text(text)
                sentences = tokenize_sentences(cleaned)
                all_tokens.extend(sentences)
                total_files += 1

    print(f"Processed {total_files} files")
    print(f"Total sentences: {len(all_tokens)}")

    word_counts = Counter()
    for sent in all_tokens:
        word_counts.update(sent)

    filtered_tokens = [
        [w for w in sent if word_counts[w] >= 5]
        for sent in all_tokens
    ]
    filtered_tokens = [s for s in filtered_tokens if s]

    vocab_size = len(set(w for s in filtered_tokens for w in s))
    print(f"Vocabulary size (freq >= 5): {vocab_size}")

    print("Training Word2Vec model...")
    model = Word2Vec(
        sentences=filtered_tokens,
        vector_size=300,
        window=5,
        min_count=5,
        sg=1,
        negative=15,
        epochs=20,
        workers=4,
        seed=42
    )

    print(f"Model vocabulary size: {len(model.wv)}")
    print(f"Corpus count: {model.corpus_count}")
    print(f"Total words trained: {model.corpus_total_words}")

    model.save(str(MODEL_PATH))
    print(f"Model saved to {MODEL_PATH}")

    print("\nTesting with most_similar:")
    test_words = [
        "Հայաստան",
        "Երևան",
        "Սպորտ",
        "Աշխատանք",
        "Խույզ",
        "Տնտեսություն",
        "Կուլտուրա",
        "Պողոտա",
        "Բازی",
        "Աွտոբուս"
    ]

    for word in test_words:
        try:
            similar = model.wv.most_similar(word, topn=5)
            print(f"\n{word}:")
            for w, score in similar:
                print(f"  {w}: {score:.4f}")
        except KeyError:
            print(f"\n{word}: Not in vocabulary")


if __name__ == "__main__":
    main()
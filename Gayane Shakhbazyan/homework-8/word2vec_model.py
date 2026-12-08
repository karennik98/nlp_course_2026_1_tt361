import os
import re
import unicodedata
from pathlib import Path
from gensim.models import Word2Vec

CATEGORIES = [
    "accidents",
    "culture",
    "economy",
    "politics",
    "society",
    "sport",
    "weather",
]


def normalize_armenian_text(text: str) -> str:
    # Normalize Unicode representation
    text = unicodedata.normalize("NFC", text)
    # Lowercase
    text = text.lower()

    # Handle dates and times (e.g., 12/05/2026, 12.05.2026, 2026-05-12, 14:30, 2026թ.)
    text = re.sub(r"\b\d{1,4}[./-]\d{1,2}[./-]\d{1,4}\b", " ", text)
    text = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", " ", text)
    text = re.sub(r"\b\d+\s*թ\.?\b", " ", text)

    # Remove remaining numbers 
    text = re.sub(r"[0-9]+", " ", text)

    return text


def split_sentences(text: str) -> list[str]:
    # Split on Armenian sentence-ending punctuation (։, ՞, ՜) and standard (. ! ?)
    sentences = re.split(r"[։՞՜.!?]+\s*", text)
    return [s.strip() for s in sentences if s.strip()]


def tokenize_armenian_sentence(sentence: str) -> list[str]:
    cleaned = re.sub(r"[^\u0530-\u058Fa-zA-Z\s]", " ", sentence)
    cleaned = re.sub(r"[՝՛՜՞։]", " ", cleaned)
    tokens = cleaned.split()
    return [tok for tok in tokens if len(tok) > 1 or tok in {"ու", "է", "ա"}]


def load_and_preprocess_corpus(dataset_dir: str) -> list[list[str]]:
    sentences_corpus: list[list[str]] = []
    root = Path(dataset_dir)

    for category in CATEGORIES:
        cat_path = root / category
        if not cat_path.exists():
            print(f"Warning: category folder not found: {cat_path}")
            continue

        for file_path in cat_path.glob("*.txt"):
            with open(file_path, "r", encoding="utf-8") as f:
                raw_text = f.read()

            normalized = normalize_armenian_text(raw_text)
            for sent in split_sentences(normalized):
                tokens = tokenize_armenian_sentence(sent)
                if tokens:
                    sentences_corpus.append(tokens)

    return sentences_corpus


def train_armenian_word2vec(
    dataset_dir: str = "./dataset",
    model_output_path: str = "armenian_word2vec.model",
):
    print("Loading and preprocessing Armenian news dataset...")
    sentences = load_and_preprocess_corpus(dataset_dir)
    print(f"Total preprocessed sentences: {len(sentences)}")

    print("Training Word2Vec model (Skip-gram + Negative Sampling)...")
    model = Word2Vec(
        sentences=sentences,
        vector_size=300,
        window=5,
        min_count=5,       
        sg=1,              
        negative=15,       
        sample=1e-4,       
        workers=os.cpu_count() or 4,
        epochs=20,
        seed=42,
    )

    model.save(model_output_path)
    print(f"Model saved to {model_output_path}")
    print(f"Vocabulary size: {len(model.wv)}")
    return model


if __name__ == "__main__":
    model = train_armenian_word2vec(
        dataset_dir="path/to/your/dataset",
        model_output_path="armenian_word2vec.model",
    )

    # Quick semantic sanity check
    test_words = ["տնտեսություն", "քաղաքականություն", "սպորտ", "եղանակ"]
    for word in test_words:
        if word in model.wv:
            similar = model.wv.most_similar(word, topn=5)
            print(f"\nMost similar to '{word}':")
            for sim_word, score in similar:
                print(f"  {sim_word}: {score:.4f}")

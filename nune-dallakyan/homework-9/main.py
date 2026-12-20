import re
import unicodedata
from pathlib import Path
from gensim.models import Word2Vec
import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "ilur-news-corpus" / "train"

files = sorted(DATA_DIR.rglob("*.txt"))

print("=" * 50)
print("ARMENIAN WORD2VEC LAB")
print("=" * 50)

print("Total files:", len(files))

if not files:
    raise ValueError("Dataset files not found!")


def preprocess(text):

    text = unicodedata.normalize("NFKC", text)

    text = text.lower()

    text = text.replace("և", "եւ")

    text = re.sub(r"https?://\S+", " ", text)

    text = re.sub(
        r"\d{1,4}[./-]\d{1,2}[./-]\d{1,4}",
        " ", text
    )

    text = re.sub(
        r"\d{1,2}:\d{2}(?::\d{2})?(?:-ին)?",
        " ", text
    )

    text = re.sub(
        r"\d+(?:[-–](?:ին|ի|ը|րդ))?",
        " ", text
    )

    raw_sentences = re.split(
        r"[։.!?…\n]+", text
    )

    sentences = []

    for sentence in raw_sentences:

        sentence = re.sub(
            r"[՞՜՛՚]", "", sentence
        )

        words = re.findall(
            r"[ա-ֆ]+", sentence
        )

        if len(words) > 1:
            sentences.append(words)

    return sentences


sentences = []

for file in files:

    text = file.read_text(encoding="utf-8-sig")

    sentences.extend(preprocess(text))

if not sentences:
    raise ValueError("No training sentences found!")

print("\nPREPROCESSING RESULTS")
print("-" * 50)

print("Total sentences:", len(sentences))

print(
    "Total words:",
    sum(len(sentence) for sentence in sentences)
)

print("\nExample sentences:")

for sentence in sentences[:3]:
    print(sentence)

print("\nTraining Word2Vec model...")

model = Word2Vec(
    sentences=sentences,
    vector_size=300,
    window=5,
    min_count=5,
    sg=1,
    negative=15,
    hs=0,
    epochs=20,
    workers=4,
    seed=42
)

print("\nTraining completed!")

print("\nMODEL INFORMATION")
print("-" * 50)

print("Vocabulary size:", len(model.wv))
print("Vector size:", model.vector_size)
print("Window size:", model.window)
print("Negative samples:", model.negative)
print("Epochs:", model.epochs)
print("Architecture: Skip-gram")


model.save(
    str(BASE_DIR / "armenian_word2vec.model")
)

print("\nModel saved successfully!")


print("\nMOST SIMILAR WORDS")
print("-" * 50)

test_words = [
    "հայաստան",
    "երեւան",
    "ֆուտբոլ",
    "տնտեսություն",
    "բանկ",
    "կառավարություն",
    "մշակույթ",
    "եղանակ"
]

for word in test_words:

    print(f"\nWord: {word}")

    if word in model.wv:

        similar_words = model.wv.most_similar(
            word,
            topn=5
        )

        for similar_word, score in similar_words:

            print(
                f"{similar_word}: {score:.4f}"
            )

    else:

        print("Word not found in vocabulary.")


print("\nCOSINE SIMILARITY")
print("-" * 50)

word_pairs = [
    ("հայաստան", "երեւան"),
    ("ֆուտբոլ", "մարզիկ"),
    ("տնտեսություն", "բանկ"),
    ("կառավարություն", "նախարար"),
    ("ֆուտբոլ", "եղանակ")
]

for word1, word2 in word_pairs:

    if word1 in model.wv and word2 in model.wv:

        score = model.wv.similarity(
            word1, word2
        )

        print(
            f"{word1} - {word2}: {score:.4f}"
        )

    else:

        print(
            f"{word1} - {word2}: Not found"
        )


print("\nWORD VECTOR EXAMPLE")
print("-" * 50)

word = "հայաստան"

if word in model.wv:

    vector = model.wv[word]

    print("Word:", word)
    print("Vector shape:", vector.shape)
    print("First 10 values:", vector[:10])


print("\nWORD ANALOGY")
print("-" * 50)

required_words = [
    "հայաստան",
    "երեւան",
    "մոսկվա"
]

if all(word in model.wv for word in required_words):

    results = model.wv.most_similar(
        positive=["հայաստան", "մոսկվա"],
        negative=["երեւան"],
        topn=5
    )

    print("հայաստան - երեւան + մոսկվա")

    for word, score in results:

        print(f"{word}: {score:.4f}")

else:

    print("Required words not found.")


print("\n" + "=" * 50)
print("LAB COMPLETED!")
print("=" * 50)
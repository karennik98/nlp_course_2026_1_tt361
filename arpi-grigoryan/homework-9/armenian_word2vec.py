
import os
import re
import unicodedata
import numpy as np
import pandas as pd
from collections import Counter
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

def preprocess_text(text, min_len=2, stop_words=None):
    if not isinstance(text, str):
        return []
    if stop_words is None:
        stop_words = {"ին"}
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("եւ", "և")
    text = text.lower()

    text = re.sub(r"\b\d{1,4}[./-]\d{1,2}[./-]\d{1,4}\b", " ", text)
    text = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", " ", text)
    text = re.sub(r"\d+", " ", text)

    pattern = r"[\u0589:.!?…]+(?=\s|[^\W\d_]|$)"
    sentences = [s.strip() for s in re.split(pattern, text.strip()) if s.strip()]

    tokenized_sentences = []
    for sentence in sentences:
        sentence = re.sub(r"[\u055B\u055C\u055E]", "", sentence)
        clean_sentence = re.sub(r"[^\w\s]|_", " ", sentence)
        words = [w for w in clean_sentence.split() if len(w) >= min_len and w not in stop_words]
        if words:
            tokenized_sentences.append(words)

    return tokenized_sentences

def preprocess_dataframe(df, text_col, min_len=2, min_freq=5, valid_words=None):
    tokenized_series = df[text_col].apply(lambda x: preprocess_text(x, min_len=min_len))

    if valid_words is None:
        word_counts = Counter(word for doc in tokenized_series for sentence in doc for word in sentence)
        valid_words = {word for word, count in word_counts.items() if count >= min_freq}

    def filter_rare(doc):
        filtered_doc = []
        for sentence in doc:
            filtered_sent = [w for w in sentence if w in valid_words]
            if filtered_sent:
                filtered_doc.append(filtered_sent)
        return filtered_doc

    return tokenized_series.apply(filter_rare), valid_words

def dir2df(path):
    df = pd.DataFrame(columns=["text", "category"])
    for root, dirs, files in os.walk(path):
        for filename in files:
            if filename.endswith(".txt"):
                file_path = os.path.join(root, filename)
                category = os.path.basename(root)
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                df = pd.concat([df, pd.DataFrame({"text": [content], "category": [category]})], ignore_index=True)
    return df


script_dir = os.path.dirname(os.path.abspath(__file__))

if os.path.isfile(os.path.join(script_dir, "train.csv")):
  traindf = pd.read_csv(os.path.join(script_dir, "train.csv"))
else:
  train_path = os.path.join(script_dir, "ilur-news-corpus", "train")
  traindf = dir2df(train_path)
  traindf = traindf.sample(frac=1, ignore_index=True)
  traindf.to_csv(os.path.join(script_dir, "train.csv"), index=False)

if os.path.isfile(os.path.join(script_dir, "test.csv")):
  testdf = pd.read_csv(os.path.join(script_dir, "test.csv"))
else:
  test_path = os.path.join(script_dir, "ilur-news-corpus", "test")
  testdf = dir2df(test_path)
  testdf = testdf.sample(frac=1, ignore_index=True)
  testdf.to_csv(os.path.join(script_dir, "test.csv"), index=False)


traindf["tokens"], valid_words = preprocess_dataframe(traindf, text_col="text", min_len=2, min_freq=5)
testdf["tokens"], _ = preprocess_dataframe(testdf, text_col="text", min_len=2, valid_words=valid_words)

#Model Development

sentences = [sentence for doc in traindf["tokens"] for sentence in doc]

model_path = os.path.join(script_dir, "word2vec_armenian.model")

if os.path.isfile(model_path):
    model = Word2Vec.load(model_path)
else:
    model = Word2Vec(
        sentences=sentences,
        vector_size=300,
        window=5,
        negative=15,
        epochs=20,
        sg=1,
        hs=0,
        min_count=1,
        workers=os.cpu_count() or 4,
        seed=42
    )
    model.save(model_path)


analogy_file = os.path.join(script_dir, "word_analogy_task_hy.txt")

score, sections = model.wv.evaluate_word_analogies(analogy_file, case_insensitive=True)

print(f"Accuracy: {score:.2%}\n")

for section in sections:
    correct = len(section["correct"])
    incorrect = len(section["incorrect"])
    total = correct + incorrect
    acc = (correct / total * 100) if total > 0 else 0
    print(f"{section['section']}: {acc:.2f}% ({correct}/{total})")


def document_vector(doc, model):
    words = [word for sentence in doc for word in sentence if word in model.wv]
    if not words:
        return np.zeros(model.vector_size)
    
    return np.mean(model.wv[words], axis=0)

X_train = np.vstack(traindf["tokens"].apply(lambda doc: document_vector(doc, model)))
y_train = traindf["category"]

X_test = np.vstack(testdf["tokens"].apply(lambda doc: document_vector(doc, model)))
y_test = testdf["category"]


clf = LogisticRegression(max_iter=1000, random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

print("\nClassification Report:")
print(f"testdf accuracy: {accuracy_score(y_test, y_pred):.2%}\n")
print(classification_report(y_test, y_pred))
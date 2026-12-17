import argparse
import glob
import os
import re
import unicodedata

import numpy as np

# Հայկական տառեր՝ մեծատառեր (Ա-Ֆ) + փոքրատառեր (ա-և, ներառյալ «և»-ը)
ARM = "\u0531-\u0556\u0561-\u0587"
HYPHENS = "-\u058A\u2010"  # սովորական գծիկ, հայկական գծիկ, U+2010


def normalize_armenian(text: str) -> str:
    # NFKC-ն նաև հայկական լիգատուրաները (U+FB13..FB17) վերածում է սովորական տառերի
    text = unicodedata.normalize("NFKC", text)

    # Շեշտի/հարցական/բացականչական նշանները բառի ներսում են (ի՞նչ, ո՞վ) — պարզապես հանում ենք,
    # որ բառը չկտրվի երկու մասի
    text = re.sub("[\u055B\u055C\u055E]", "", text)

    # Ամսաթվեր և ժամեր
    text = re.sub(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b", " ", text)
    text = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", " ", text)
    # Թվեր (նաև տասնորդականները՝ 3.5, 1,200), որ կետը նախադասություն չկտրի
    text = re.sub(r"\d+(?:[.,]\d+)*", " ", text)

    # Միատառ հապավումներ (թ., ք., գ., հ.) — կետը չպետք է նախադասություն ավարտի
    text = re.sub(rf"(?<![{ARM}])[{ARM}]\.", " ", text)

    # Թողնում ենք՝ հայկական/լատինական տառեր, գծիկներ, նախադասության սահմաններ, բացատներ
    text = re.sub(rf"[^{ARM}a-zA-Z{HYPHENS}։.!?…\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_and_tokenize(text: str) -> list[list[str]]:
    sentences = re.split(r"[։.!?…]+", text)
    # բառ = տառեր, կամ տառեր՝ գծիկով իրար միացած (ինչ-որ, ուր-որ)
    word_re = re.compile(rf"[{ARM}a-zA-Z]+(?:[{HYPHENS}][{ARM}a-zA-Z]+)*")
    tokenized = []
    for sent in sentences:
        tokens = word_re.findall(sent.lower())
        if tokens:
            tokenized.append(tokens)
    return tokenized


def load_corpus(dataset_dir: str) -> list[list[str]]:
    """Ռեկուրսիվ կարդում է dataset_dir-ի բոլոր .txt ֆայլերը (ցանկացած ենթապանակներով)."""
    corpus = []
    file_paths = glob.glob(os.path.join(dataset_dir, "**", "*.txt"), recursive=True)
    # Սրանք կորպուս չեն (արդյունքների և անալոգիաների ֆայլեր)՝ բաց ենք թողնում
    skip = ("results_armenian", "word_analogy")
    file_paths = [p for p in file_paths if not os.path.basename(p).lower().startswith(skip)]
    print(f"Գտնված .txt ֆայլեր: {len(file_paths)}")
    for file_path in file_paths:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            raw_text = f.read()
        corpus.extend(split_and_tokenize(normalize_armenian(raw_text)))
    return corpus


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -15.0, 15.0)
    return 1.0 / (1.0 + np.exp(-x))


class SkipGramWord2Vec:
    def __init__(
        self,
        vector_size: int = 300,
        window: int = 5,
        min_count: int = 5,
        negative: int = 15,
        epochs: int = 20,
        lr: float = 0.025,
        min_lr: float = 0.0001,
        table_size: int = 5_000_000,
        seed: int = 42,
    ):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.negative = negative
        self.epochs = epochs
        self.lr = lr
        self.min_lr = min_lr
        self.table_size = table_size
        self.rng = np.random.default_rng(seed)
        self.word2idx: dict[str, int] = {}
        self.idx2word: list[str] = []
        self.syn0: np.ndarray | None = None
        self.syn1neg: np.ndarray | None = None
        self.neg_table: np.ndarray | None = None

    # ---------- բառապաշար ----------
    def _build_vocab(self, sentences: list[list[str]]) -> list[np.ndarray]:
        counts: dict[str, int] = {}
        for sent in sentences:
            for w in sent:
                counts[w] = counts.get(w, 0) + 1

        vocab_items = [(w, c) for w, c in counts.items() if c >= self.min_count]
        vocab_items.sort(key=lambda item: item[1], reverse=True)
        if not vocab_items:
            raise ValueError(
                f"Բառապաշարը դատարկ է (min_count={self.min_count}, "
                f"եզակի բառեր՝ {len(counts)}). Նվազեցրու min_count-ը կամ ստուգիր կորպուսը։"
            )

        self.idx2word = [w for w, _ in vocab_items]
        self.word2idx = {w: i for i, w in enumerate(self.idx2word)}
        vocab_size = len(self.idx2word)
        print(f"Բառապաշարի չափը: {vocab_size}")

        bound = 0.5 / self.vector_size
        self.syn0 = self.rng.uniform(
            -bound, bound, size=(vocab_size, self.vector_size)
        ).astype(np.float32)
        self.syn1neg = np.zeros((vocab_size, self.vector_size), dtype=np.float32)

        # Negative sampling-ի աղյուսակ՝ հաճախություն^0.75 (սլայդ 24)
        freqs = np.array([c for _, c in vocab_items], dtype=np.float64) ** 0.75
        probs = freqs / freqs.sum()
        reps = np.maximum(1, np.round(probs * self.table_size)).astype(np.int64)
        self.neg_table = np.repeat(np.arange(vocab_size, dtype=np.int32), reps)

        encoded_sentences: list[np.ndarray] = []
        for sent in sentences:
            ids = [self.word2idx[w] for w in sent if w in self.word2idx]
            if len(ids) > 1:
                encoded_sentences.append(np.array(ids, dtype=np.int32))
        return encoded_sentences

    # ---------- ուսուցում ----------
    def fit(self, sentences: list[list[str]]) -> "SkipGramWord2Vec":
        encoded = self._build_vocab(sentences)
        if not encoded:
            return self
        syn0, syn1neg, table = self.syn0, self.syn1neg, self.neg_table
        K, D = self.negative, self.vector_size

        total_steps = max(1, self.epochs * len(encoded))
        step = 0

        for epoch in range(self.epochs):
            order = self.rng.permutation(len(encoded))  # նախադասությունները խառնում ենք
            for si in order:
                sent = encoded[si]
                step += 1
                alpha = max(self.min_lr, self.lr * (1.0 - step / total_steps))
                n = len(sent)
                wins = self.rng.integers(1, self.window + 1, size=n)

                for i in range(n):
                    start = max(0, i - wins[i])
                    end = min(n, i + wins[i] + 1)
                    ctx = np.concatenate((sent[start:i], sent[i + 1:end]))
                    m = len(ctx)
                    if m == 0:
                        continue
                    t = sent[i]

                    # (m, K+1)՝ առաջին սյունը դրական, մնացածը՝ բացասական նմուշներ
                    negs = table[self.rng.integers(0, len(table), size=(m, K))]
                    samples = np.concatenate((ctx[:, None], negs), axis=1)

                    v = syn0[t]
                    U = syn1neg[samples]                      # (m, K+1, D)
                    probs = sigmoid(U @ v)                    # (m, K+1)
                    labels = np.zeros_like(probs)
                    labels[:, 0] = 1.0
                    g = (labels - probs) * alpha
                    # եթե բացասականը պատահաբար հավասար է context-ին՝ անտեսում ենք
                    g[:, 1:][negs == ctx[:, None]] = 0.0

                    grad_v = np.einsum("mk,mkd->d", g, U)
                    np.add.at(
                        syn1neg,
                        samples.ravel(),
                        (g[:, :, None] * v).reshape(-1, D),
                    )
                    syn0[t] += grad_v
            print(f"Epoch {epoch + 1}/{self.epochs} ավարտվեց")
        return self

    # ---------- օգտագործում ----------
    def get_vector(self, word: str) -> np.ndarray:
        word = unicodedata.normalize("NFKC", word).lower()
        if self.syn0 is None or word not in self.word2idx:
            raise KeyError(f"Word '{word}' not in vocabulary.")
        return self.syn0[self.word2idx[word]]

    def most_similar(self, word: str, topn: int = 5) -> list[tuple[str, float]]:
        vec = self.get_vector(word)
        norms = np.linalg.norm(self.syn0, axis=1) * np.linalg.norm(vec)
        norms = np.where(norms == 0, 1e-10, norms)
        sims = (self.syn0 @ vec) / norms
        sims[self.word2idx[unicodedata.normalize("NFKC", word).lower()]] = -np.inf
        top = np.argsort(-sims)[:topn]
        return [(self.idx2word[i], float(sims[i])) for i in top]

    def save(self, filepath: str) -> None:
        np.savez_compressed(
            filepath,
            idx2word=np.array(self.idx2word),  # unicode զանգված, pickle պետք չէ
            syn0=self.syn0,
            vector_size=np.array([self.vector_size]),
            window=np.array([self.window]),
            min_count=np.array([self.min_count]),
            negative=np.array([self.negative]),
            epochs=np.array([self.epochs]),
        )


def main():
    parser = argparse.ArgumentParser(description="Armenian Skip-gram Word2Vec (NumPy)")
    parser.add_argument(
        "--data",
        default=r"C:\Users\lusi2\OneDrive\Desktop\homework-8\ilur-news-corpus",
        help="Տվյալների պանակի ճանապարհը",
    )
    parser.add_argument("--out", default="armenian_word2vec_numpy.npz")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--test", nargs="*", default=[], help="Բառեր՝ նմանատիպերը տեսնելու համար")
    args = parser.parse_args()

    if not os.path.isdir(args.data):
        raise SystemExit(f"Ճանապարհը սխալ է. ստուգիր --data-ն ({args.data})։")

    sentences = load_corpus(args.data)
    print("Նախադասությունների քանակ:", len(sentences))
    if not sentences:
        raise SystemExit("Կորպուսը դատարկ է։")

    model = SkipGramWord2Vec(
        vector_size=300, window=5, min_count=5, negative=15, epochs=args.epochs
    )
    model.fit(sentences)
    model.save(args.out)
    print("Մոդելը պահպանվեց՝", args.out)

    for w in args.test:
        try:
            print(w, "→", model.most_similar(w))
        except KeyError as e:
            print(e)


if __name__ == "__main__":
    main()

# Task 10: GloVe vs Word2Vec vs FastText on the Brown corpus

This project trains three word-embedding models on the same data, the Brown corpus plus our own test sentences, and compares them in 4 experiments: OOV words, rare words, morphological neighbours and morphological analogies.

## Contents

| File | What it is |
|---|---|
| `GloVe_Task_Assignment.pdf` | the task |
| `explore_corpus.py` | corpus statistics → `results/corpus_stats.txt` |
| `data/custom_sentences.txt` | our hand-written test sentences (Groups 1–6) |
| `prepare_data.py` | Brown + our sentences, cleaned → `data/sentences.txt` |
| `glove.py` | our GloVe implementation in NumPy |
| `train.py` | trains the models → `models/` (log: `results/train_log.txt`) |
| `evaluate.py` | the 4 experiments → `results/evaluation.txt` |

`models/` and `data/sentences.txt` are not in git (see `.gitignore`), because they are large and the scripts rebuild them.

## How to run

Requirements: Python 3.11, NLTK and Gensim 4.4 (`pip install nltk gensim`).

```
python explore_corpus.py   # seconds   → results/corpus_stats.txt
python prepare_data.py     # seconds   → data/sentences.txt
python train.py            # ~12 min   → models/
python evaluate.py         # seconds   → results/evaluation.txt
```

## 1. Data

The task is a follow-up to an assignment that compared Word2Vec and FastText on the Brown corpus. That assignment is not in this repository (our Task 9 was a different task: Armenian Word2Vec), so all three models are trained here from scratch on the same data.

**Brown corpus** (NLTK): American English texts from 1961.

| | |
|---|---:|
| texts | 500 in 15 categories (news, fiction, science, religion, humor, …) |
| sentences | 57,340 |
| tokens | 1,161,192 (12.7% punctuation) |
| different words (lowercased) | 40,234 |
| words seen only once | 38.2% of the vocabulary |

**How often the experiment words appear in Brown:**

| Words | Count |
|---|---|
| teacher, teaching, natural, naturally, quick, quickly | 67–156, common |
| teach, teaches, compute, computer, computation, computed, computing | 7–41, rare |
| computational, unnaturalness, unnaturally | 1 |
| teachable, unteacher, supercomputer, miscomputation, unteachable, recomputation | 0 |

**Our test sentences (Groups 1–6).** The original sentences of the earlier assignment were not available, so we wrote 38 new ones (`data/custom_sentences.txt`), one group per word family:

| Group | Words |
|---|---|
| 1 | teach, teacher, teaching, teaches |
| 2 | compute, computer, computation, computed, computational |
| 3 | natural, naturally, unnaturalness |
| 4 | unteachable, recomputation (the rare words of Experiment 2) |
| 5 | quick, quickly |
| 6 | mixed sentences, computing |

Rules for the two word lists:

- The **Experiment 2 rare words** are added about 3 times each, so that every model can learn them: `unteachable` 0 → 3, `recomputation` 0 → 3, `unnaturalness` 1 → 4.
- The **Experiment 1 OOV words** are never added, because that experiment tests words the models have not seen. `prepare_data.py` stops with an error if one of them appears in our sentences.
- **`unnaturally`** is listed by the task as an OOV word, but Brown contains it once. We keep Brown unchanged, so with `min_count=1` all models learn it. This comes from the task's word list, not from the data.

**Cleaning** (`prepare_data.py`): lowercase; keep only tokens made of letters, which drops punctuation, numbers and tokens like `it's` or `well-known` (about 2%); drop sentences with fewer than 2 words.

| Result | |
|---|---:|
| sentences | 55,858 (55,820 Brown + 38 ours) |
| words | 981,113 |
| vocabulary | 40,191 |

## 2. Models

All models use the task's settings: `vector_size=100`, `window=5`, `epochs=10`, `min_count=1`.

| Model | How it learns | Other settings |
|---|---|---|
| **Word2Vec** (Gensim) | predicts the neighbours of every word; one vector per word | skip-gram, negative sampling 5 |
| **FastText** (Gensim) | like Word2Vec, but a word vector is the sum of its character n-grams (`<te`, `tea`, `each`, …), so it can build vectors for unseen words | skip-gram, n-grams of 3–6 letters |
| **GloVe-10** (`glove.py`) | builds a co-occurrence matrix of the whole corpus, then fits vectors so that `w_i · c_j + b_i + b_j ≈ log X_ij` | learning rate 0.05, AdaGrad, x_max 100 |
| **GloVe-30** (`glove.py`) | the same GloVe trained for 30 epochs | as above |

**Why our own GloVe.** The required packages `glove_python_binary`, `glove_python` and `glove-python3` do not install on Python 3.11 under Windows: they have no prebuilt package, and building them needs a C++ compiler. `glove.py` implements the same algorithm in about 100 lines of NumPy:

1. A co-occurrence matrix with window 5, where a neighbour at distance d adds 1/d (2.85 million non-zero pairs).
2. The weighted least-squares loss with f(x) = min(1, (x/100)^0.75).
3. AdaGrad in shuffled mini-batches.
4. Final vector = word vector + context vector.

**Why a second GloVe.** At 10 epochs GloVe is still under-trained: the loss is still falling (0.0172 at epoch 10, 0.0115 at epoch 30), and the neighbours of common words are poor. Word2Vec makes many more updates per epoch, so 10 epochs are enough for it but not for GloVe; the GloVe paper uses 50–100. GloVe-10 is the comparison the task asks for, and GloVe-30 shows how far more training gets GloVe.

| Model | Training time |
|---|---:|
| Word2Vec | 0.2 min |
| FastText | 0.5 min |
| GloVe-10 | 2.7 min |
| GloVe-30 | 8.2 min |

Quick check on common words (6 nearest neighbours):

| Word | Word2Vec | FastText | GloVe-10 | GloVe-30 |
|---|---|---|---|---|
| man | woman, gentleman, victim, boy | madman, oman, woman, wyman | having, nearly, good, who | woman, girl, young, child, boy |
| monday | tuesday, wednesday, thursday, friday | tuesday, sunday, thursday, mondays | at, tuesday, life, death | tuesday, friday, saturday, night |

## 3. Results

Full output: `results/evaluation.txt`.

### Experiment 1: OOV words

| Word | Count | Word2Vec | FastText | GloVe-10 | GloVe-30 |
|---|---:|---|---|---|---|
| teachable | 0 | no vector | built from n-grams | no vector | no vector |
| unteacher | 0 | no vector | built from n-grams | no vector | no vector |
| supercomputer | 0 | no vector | built from n-grams | no vector | no vector |
| miscomputation | 0 | no vector | built from n-grams | no vector | no vector |
| unnaturally | 1 | in vocabulary | in vocabulary | in vocabulary | in vocabulary |

The FastText vectors for unseen words are meaningful. They are close to their seen relatives:

| OOV word | Similarity to relative | FastText nearest neighbours |
|---|---|---|
| teachable | teach 0.78 | unteachable, invaluable, unachievable, unimpeachable |
| unteacher | teacher 0.93 | teacher, unteach, aeschbacher, preacher |
| supercomputer | computer 0.92 | computer, prepolymer, compiler, amplifier |
| miscomputation | computation 0.96 | recomputation, computation, menstruation, elucidation |

**Only FastText handles OOV words.** Word2Vec and GloVe store one vector per seen word, so a new word has no vector at all. FastText builds the vector from the word's pieces (`teach`, `comput`, …), so the result is close to the right word. Its neighbours also show the downside: words that only *look* similar (`menstruation`, `aeschbacher`) end up close too.

### Experiment 2: Rare words (cosine similarity)

| Pair | Counts | Word2Vec | FastText | GloVe-10 | GloVe-30 |
|---|---:|---:|---:|---:|---:|
| unteachable ~ teacher | 3 / 89 | 0.712 | 0.681 | −0.909 | −0.750 |
| recomputation ~ computation | 3 / 10 | 0.834 | **0.969** | 0.972 | 0.895 |
| unnaturalness ~ natural | 4 / 159 | 0.580 | **0.800** | −0.825 | −0.093 |

- **FastText is the most reliable.** All three pairs are clearly similar, because the rare word shares most of its n-grams with its relative.
- **Word2Vec does reasonably well** here (0.58–0.83). Our sentences put the rare word right next to its relative (*"Some students seemed unteachable to the tired teacher"*), so skip-gram learns them from the same context, even from 3 examples.
- **GloVe is unstable for rare words.** It gives −0.909 and −0.825, the *opposite* of similar, and one high value (0.972). A word seen 3 times has only a few co-occurrence pairs, all with small counts that get very small weights f(x), so its vector is fitted from very little information. 30 epochs help a little but do not fix it.

### Experiment 3: Morphology (5 nearest neighbours)

| Word | Word2Vec | FastText | GloVe-10 | GloVe-30 |
|---|---|---|---|---|
| teaching | counseling, intensive, selecting, training, nutrition | aching, preaching, researching, teachings, beaching | health, weather, medical, scientific, anxiety | skill, background, research, scientific, cultural |
| computation | iocs, boomerangs, enrichment, lookup, glossary | recomputation, compilation, compensation, complication, consummation | eleanor, arterial, tenuous, hawthorne, richards | philippines, prejudices, gunfire, tr, brandt |

- **FastText finds forms of the same word** (`teachings`, `recomputation`), but also words that only share letters (`aching`, `beaching`, `compensation`). This is the strength and the weakness of n-grams.
- **Word2Vec finds words used in similar contexts** (`training`, `counseling` for teaching). For `computation`, seen only 10 times, the neighbours are noise.
- **GloVe-30 finds topic-related words for `teaching`** (skill, research, scientific). **GloVe-10's neighbours are noise,** and all of them have similarity 0.99. Rare and medium-frequency words have not moved far from a shared direction yet, so they all look alike. For `computation` both GloVe models give noise.
- **No model lists the other family members** (teach, teacher, teaches; compute, computer). 1 million words is too little data for that.

### Experiment 4: Morphological analogies

| Analogy | Expected | Word2Vec | FastText | GloVe-10 | GloVe-30 |
|---|---|---|---|---|---|
| teacher : teaching = computer : ? | computing | ✗ (detection) | **✓ rank 1** | ✗ (professors) | ✗ (poison) |
| natural : naturally = quick : ? | quickly | ✗ (cathy) | **✓ rank 1** | rank 5 (lewis) | ✗ (trot) |

FastText's top 5 answers are `computing, compiling, combing, combining, measuring` and `quickly, sickly, quickie, slyly, joyfully`. It gets both analogies right, because the difference `naturally − natural` is mostly the n-grams of `-ly`, and adding it to `quick` lands on `quickly`. The other answers also end in `-ing` or `-ly`. Word2Vec and GloVe have no information about word endings and fail. GloVe-10's `quickly` at rank 5 among adverbs (finally, gradually, suddenly) is the only partial success.

## 4. Conclusions

| | Word2Vec | FastText | GloVe |
|---|---|---|---|
| OOV words | no vector | ✅ meaningful vectors | no vector |
| Rare words | good when the context is clear | ✅ best | unstable, even negative |
| Morphological neighbours | context words | ✅ word forms, plus look-alikes | noise, or topic words at 30 epochs |
| Morphological analogies | 0 / 2 | ✅ 2 / 2 | 0 / 2 (one at rank 5) |
| Common words | ✅ good | good, plus look-alikes | needs more epochs |

1. **FastText wins every experiment of this task,** because all 4 experiments are about word form. Character n-grams let it handle unseen words, rare words and suffix analogies (`-ing`, `-ly`).
2. **The price of n-grams** is neighbours that only look alike (`aching` for teaching, `madman` for man). For meaning, Word2Vec's neighbours are often cleaner.
3. **Word2Vec** learns meaning from local context and works well for common words, but it has nothing for unseen words and little for rare ones.
4. **GloVe** is the weakest on this small corpus. It learns from global counts, and with 1 million words most counts are tiny. It needs more epochs than the others: at 30 epochs its common-word neighbours become good (`man` → woman, girl, boy), but rare words stay unreliable. Like Word2Vec, it cannot handle OOV words. GloVe is normally trained on billions of words, where these problems disappear.
5. **Limits of this comparison:**
   - Brown is small (1 million words).
   - The test words are rare even after adding our 38 sentences.
   - Groups 1–6 are our own sentences, not the original ones.
   - GloVe is our own implementation, not the `glove_python` package.

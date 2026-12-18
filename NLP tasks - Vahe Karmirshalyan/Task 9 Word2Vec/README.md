# Task 9: Armenian Word2Vec on the iLur news corpus

This project trains a Word2Vec skip-gram model with negative sampling (Gensim) on the iLur Armenian news corpus, then checks the word vectors with nearest neighbours and an analogy test.

## Contents

| File | What it is |
|---|---|
| `Armenian Word2Vec Model Development Task.docx` | the task |
| `ilur-news-corpus.7z` | the corpus archive |
| `analysis/explore_corpus.py` | corpus analysis script; writes `analysis/output/corpus_stats.txt` |
| `CORPUS_REPORT.md` | findings of the analysis: structure, size, character problems, numbers, sentences |
| `preprocess.py` | cleaning pipeline: raw files → `data/processed/sentences.txt` |
| `PREPROCESSING.md` | detailed explanation of every cleaning step |
| `train.py` | trains the model → `models/word2vec.model` |
| `evaluate.py` | nearest neighbours and analogy test → `results/evaluation.txt` |
| `results/evaluation.txt` | the evaluation output |

`data/` and `models/` are not in git (see `.gitignore`), because they are large and can be rebuilt.

## How to run

Requirements: Python 3.12 and Gensim 4.4 (`pip install gensim`).

1. Unpack `ilur-news-corpus.7z` into `data/raw/`. This gives `data/raw/ilur-news-corpus/` and `data/raw/word_analogy_task_hy.txt`.
2. Run the scripts from the task folder:

```
python preprocess.py    # ~1.5 min  → data/processed/sentences.txt
python train.py         # ~1.5 min  → models/word2vec.model
python evaluate.py      # seconds   → results/evaluation.txt
```

`analysis/explore_corpus.py` is optional; it only produces the numbers behind `CORPUS_REPORT.md`.

## 1. Data

The iLur news corpus contains 12,428 Armenian news articles in UTF-8 with Windows line endings:

- a train part (9,943 files) and a test part (2,485 files)
- 7 categories: accidents, culture, economy, politics, society, sport, weather

Both parts are used together, because Word2Vec does not use the category labels.

The analysis (`CORPUS_REPORT.md`) found these main problems:

- The ASCII `:` is used as the Armenian full stop `։`, and the backtick `` ` `` as the Armenian comma `՝`.
- Numbers are glued to endings (`13-ին`, `3-րդ`, `2014թ.`). Removing only the digits would leave the junk words `ին`, `րդ`, `թ`.
- "And" is written two ways, `եւ` and `և`. The analogy file uses only `և`.
- Invisible characters, odd spaces and broken letters (`¨` for `և`, ligatures such as `ﬓ`) appear inside words.
- Latin and Cyrillic look-alike letters appear inside Armenian words (`hայ`, `uպորտ`).
- Repeated template lines, web addresses, and a JavaScript chess widget (ChessBomb) appear in sport articles.
- Armenian question and emphasis marks (`՞ ՛ ՜`) are written inside words (`ի՞նչ`).

## 2. Preprocessing

`preprocess.py` runs 9 steps. Each step is one function and prints its own statistics. `PREPROCESSING.md` explains every step with the code and examples.

| Step | Function | What it does | Result |
|---|---|---|---|
| 0 | `load_lines` | read the files; drop empty files, code blocks, lines without Armenian letters, repeated lines | 63,967 → 51,147 lines |
| 1 | `remove_urls` | remove web addresses and site names, with their Armenian endings | 272 URLs, 1,729 site names |
| 2 | `normalize_chars` | fix spaces, invisible characters, broken letters, dashes and comma look-alikes; repair look-alike letters | 71,572 characters, 207 words |
| 3 | `delete_marks` | delete `՞ ՛ ՜ ՟` and apostrophes, so that `ի՞նչ` → `ինչ` | 5,025 marks |
| 4 | `remove_numbers` | remove years (`2014թ.`) and numbers with everything glued to them | 4,886 years, 91,750 numbers |
| 5 | `split_sentences` | split at `։ : ? ! …` and at `.`, but not after abbreviations and initials | 106,164 sentences |
| 6 | `normalize_case` | lowercase; `եւ` → `և`, the word `եվ` → `և` | 20,699 replacements |
| 7 | `tokenize` | keep Armenian words (a hyphen is allowed inside); drop foreign words, single letters except `է և ի`, and sentences under 2 words | 104,139 sentences |
| 8 | `save_sentences` | write one sentence per line, words separated by spaces | `data/processed/sentences.txt` |

The cleaned corpus:

| | |
|---|---:|
| sentences | 104,139 |
| words (tokens) | 1,559,515 |
| different words | 99,083 |
| different words with count ≥ 5 | 24,752 |
| average sentence length | 15.0 words |

## 3. Model

The model is Gensim `Word2Vec`, trained in `train.py`:

| Parameter | Value | Meaning |
|---|---|---|
| `sg` | 1 | skip-gram: predict the neighbours from the centre word |
| `hs` | 0 | no hierarchical softmax |
| `negative` | 15 | negative sampling with 15 random "wrong" words per real pair |
| `vector_size` | 300 | length of each word vector |
| `window` | 5 | up to 5 words on each side count as neighbours |
| `min_count` | 5 | words seen fewer than 5 times are ignored |
| `sample` | 1e-3 | very frequent words are randomly skipped (24 words affected) |
| `epochs` | 20 | passes over the corpus; a small corpus needs many |
| `seed` | 42 | fixed random start |
| `workers` | 8 | CPU threads; Gensim does not use the GPU |

Training data and results:

- **Vocabulary:** 24,752 words, which cover 92.6% of all running words.
- **Training time:** 1.4 minutes on the CPU.
- **Result:** a matrix of 24,752 × 300 numbers.

Because 8 threads are used, two runs give slightly different vectors even with the same seed.

## 4. Evaluation

### 4.1 Nearest neighbours (cosine similarity)

| Word | Top neighbours |
|---|---|
| `դպրոց` (school) | դասարանում, սովորող, դասարաններ, միջնակարգ, գիշերօթիկ |
| `երեխա` (child) | դասարանցի, աղջիկ, տղա, զավակ, աշակերտ |
| `ֆուտբոլ` (football) | մեսսի, վոլեյբոլ, բասկետբոլ, աթլետիկա |
| `դոլար` (dollar) | մլն, դոլլարի, դոլարից, ստեռլինգով, միլիոն |
| `հունվար` (January) | հունվար-փետրվարին, դեֆլյացիան, դեվալվացիան, հունվար-ապրիլին |
| `լավ` (good) | վատ, լավն, ճիշտը, հիանալի |
| `երևան` (Yerevan) | քաղաքի, թբիլիսի, կարդիֆ, էջմիածին, արտաշատ |
| `ռուսաստան` (Russia) | ղազախստան, նիդերլանդներ, էստոնիա, plus names of chess players |

**Frequent everyday topics work well.** School, family, sport and money words get clearly related neighbours.

**Some neighbours reflect the news domain.** January is close to inflation terms because of the monthly economic reports. Russia is close to chess players because it appears often in sport results.

**Some words are noisy.** `կառավարություն`, `նախագահ`, `բանակ` and `կարմիր` have neighbours with no clear common meaning (full list in `results/evaluation.txt`).

### 4.2 Analogy test (`word_analogy_task_hy.txt`)

Each question has the form `a : b = c : ?`. The model answers with the word closest to `b − a + c`, and the answer counts only if it is exactly the expected word (top-1). A question can be answered only if all 4 words are in the vocabulary. **Coverage** is the share of such questions.

| Section | Total | Answered | Coverage | Correct | Accuracy |
|---|---:|---:|---:|---:|---:|
| capital-common-countries | 506 | 72 | 14.2% | 0 | 0.0% |
| capital-world | 4,369 | 91 | 2.1% | 2 | 2.2% |
| currency | 866 | 28 | 3.2% | 0 | 0.0% |
| city-in-state | 56 | 30 | 53.6% | 0 | 0.0% |
| family | 506 | 72 | 14.2% | 6 | 8.3% |
| gram1-adjective-to-adverb | 992 | 182 | 18.3% | 0 | 0.0% |
| gram2-opposite | 812 | 272 | 33.5% | 0 | 0.0% |
| gram3-superlative | 1,122 | 210 | 18.7% | 0 | 0.0% |
| gram4-present-participle | 1,056 | 156 | 14.8% | 1 | 0.6% |
| gram5-nationality-adjective | 1,599 | 495 | 31.0% | 14 | 2.8% |
| gram6-past-tense | 1,560 | 12 | 0.8% | 0 | 0.0% |
| gram7-plural | 1,332 | 110 | 8.3% | 3 | 2.7% |
| gram8-plural-verbs | 870 | 132 | 15.2% | 0 | 0.0% |
| **Total** | **15,646** | **1,862** | **11.9%** | **26** | **1.4%** |

Correct answers given by the model:

- `չինաստան : չինացի = բուլղարիա : բուլղարացի`
- `տղամարդ : տղամարդիկ = կին : կանայք`
- `երևան : հայաստան = կոպենհագեն : դանիա`
- `մտածել : մտածող = առաջացնել : առաջացնող`

## 5. Conclusions

1. **The model learned real meaning.** Nearest neighbours of common words are clearly related, and a few analogies are solved: country → nationality, singular → plural, capital → country.
2. **Analogy coverage is low (11.9%).** The test was made for a much larger vocabulary. Many of its words (world capitals, currencies, verb forms) appear fewer than 5 times in 1.5 million words of Armenian news, or not at all.
3. **Analogy accuracy is low (1.4%).** There are three reasons:
   - The corpus is very small. English Word2Vec models reach 30–70% on this kind of test, but they are trained on hundreds of millions of words or more.
   - Armenian has many word forms. One word is split into many forms (`դոլար`, `դոլարի`, `դոլարից`), so each form is rarer, and the test requires the exact form.
   - The settings were not tuned. 300 dimensions is large for 1.5 million words.
4. **Preprocessing visibly helped.** Junk tokens such as `ին`, `րդ`, `թ` and the split `եւ` no longer reach the vocabulary, and the analogy file's `և` matches the corpus.

## 6. Possible improvements

- **Tune the settings:**
  - `vector_size=100`, which suits a small corpus better
  - a larger `window`
  - `min_count=3`, for higher coverage
  - more `epochs`
- **Use a larger Armenian corpus,** for example Wikipedia or more news, which would help both coverage and accuracy.
- **Try FastText,** which builds vectors from parts of words. It suits Armenian morphology and gives vectors even for unseen word forms.
- **Report top-5 accuracy** besides the strict top-1.

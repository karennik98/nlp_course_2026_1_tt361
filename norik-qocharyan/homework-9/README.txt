NATURAL LANGUAGE PROCESSING — LAB 9
Norik Qocharyan | Group tt361

Armenian Word2Vec

Input: ilur-news-corpus.7z (original dataset).
Only the train directory is used for training. The test directory is not used.
The text is normalized as Unicode, lowercased, split into sentences, and
tokenized into Armenian words. Numbers, dates and punctuation are excluded.

Required parameters:
    Skip-gram architecture, vector size 300, context window 5,
    15 negative samples, 20 epochs, minimum word count 5.

Standard implementation (Gensim):
    python -m pip install -r requirements.txt
    python train_word2vec.py

The standard script extracts the corpus and saves:
    models/armenian_word2vec.model
    models/armenian_vectors.kv

A custom Skip-gram with negative sampling implementation is also included.
It uses a Python preprocessing wrapper and a C training loop; this requires
NumPy and a C compiler. It uses a random context radius up to 5, frequent-word
subsampling, negative sampling distribution proportional to frequency^0.75,
and stochastic gradient updates:
    python train_custom.py

The custom output is a standard binary Word2Vec embedding file.
The preprocessing output (corpus_stats.txt) is from the original corpus.

Included trained result:
models/armenian_word2vec.bin.gz contains 22,096 Armenian words, each with
300 floating-point components. It was produced by the custom Skip-gram
trainer after all 20 epochs, using the supplied original training corpus.
training_results.txt records the actual training epochs and examples.
To open it with Gensim:
    from gensim.models import KeyedVectors
    wv = KeyedVectors.load_word2vec_format('models/armenian_word2vec.bin.gz', binary=True)

The included Word2Vec binary is gzip-compressed for GitHub web upload.
It can be loaded directly with Gensim using the command above, or unpacked
with gzip -d models/armenian_word2vec.bin.gz for the original binary.

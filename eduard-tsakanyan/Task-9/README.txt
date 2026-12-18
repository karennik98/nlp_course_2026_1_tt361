Lab 9 | Word2Vec embeddings for Armenian text
Eduard Tsakanyan, TT361

The supplied ilur archive contains the original training and test corpus.
Only training documents are read. Preprocessing normalizes Armenian text,
lowercases it, splits sentences, and keeps Armenian letter sequences.

Model configuration:
    Skip-gram, 300 components, context window 5, minimum count 5,
    15 negative samples, 20 epochs.

The existing model and training log are retained from the earlier run
using the included custom Skip-gram trainer. No independent training
run was performed for this copy. The binary is in models/ and contains
22,096 vectors of 300 dimensions. New similarity examples were computed
directly from this saved model using NumPy.

Inspect the binary and find nearest neighbors:
    python -m pip install numpy
    python inspect_vectors.py
    python inspect_vectors.py դպրոց գիրք ֆուտբոլ

To reproduce training:
    python -m pip install -r requirements.txt
    python train_word2vec.py

The Gensim implementation saves its native model and keyed vectors.
The alternative custom training loop (train_custom.py and sgns.c) needs
a C compiler and NumPy. It writes the standard binary Word2Vec format.
Run python train_custom.py to recreate the included type of model.

corpus_stats.txt and training_results.txt document the original run.
similarity_results.txt contains the newly calculated neighbor examples.

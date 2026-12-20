# Homework 10 - Nune Dallakyan

This lab compares Word2Vec, FastText, and GloVe on the Brown corpus and the sentences in `extra_sentences.txt`.

## How to run

From this folder, run `python main.py` to train the models, `python glove_test.py` for the five-word test, and `python check_glove.py` to inspect the saved `glove_vectors.kv` model.

## GloVe sanity check

On the five-word corpus, training loss decreased from 1.880620 to 1.116918 over 20 epochs. Cosine similarities with `teaching` were 0.9987 for `teacher`, 0.0165 for `school`, and -0.3834 for `football`.

On the full corpus, subtracting the mean vector did not improve the nearest neighbors of `teaching`. After centering, `management`, `domestic`, and `anxiety` still scored above 0.99. The small test showed that the training loss can decrease, but the full-corpus similarity issue remains unresolved.

## Out-of-vocabulary words

FastText can build a vector for a word that was not seen during training by combining learned vectors for its character n-grams. These short letter sequences can be shared with known words. The Word2Vec and GloVe implementations in this lab only return vectors for words in their training vocabularies.

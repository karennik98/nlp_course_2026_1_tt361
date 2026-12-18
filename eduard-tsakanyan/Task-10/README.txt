Lab 10 | Comparing word embeddings
Eduard Tsakanyan, TT361

Word2Vec, FastText and GloVe are compared using the Brown corpus and the
same additional sentences. The six original exercise groups were not
available; replacement sentences are defined in compare_embeddings.py.

All three models use 100 dimensions and ten epochs with context window 5.
The GloVe implementation minimizes a weighted squared error between the
dot product (plus biases) and log co-occurrence counts. It uses the
PyTorch backend if the legacy glove package cannot be imported.

Four experiments are recorded in comparison.csv:
    1. Vectors for words outside the vocabulary.
    2. Cosine similarities between rare and related common words.
    3. Five closest neighbors for teaching and computation.
    4. Vector arithmetic for two word analogies.

Review the saved results:
    python summarize_comparison.py

The model file, comparison table and training log come from the prior
execution on 56,845 sentences. This version does not claim a separate
new training run. The summary script newly calculates OOV coverage and
the mean similarity of the three tested rare-word pairs from that table.

Reproduce training in Colab:
    python -m pip install -r requirements.txt
    python compare_embeddings.py

The included GloVe vectors were trained using PyTorch. Word2Vec and FastText
models were trained previously but are not packaged because of their size.
Re-executing the comparison script saves all three models and new results.

FastText represented four out of four genuinely unseen test words. It
also ranked computing and quickly first for the two analogies. This shows
the usefulness of subword information in these particular examples.

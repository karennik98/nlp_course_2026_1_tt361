NATURAL LANGUAGE PROCESSING — LAB 10
Norik Qocharyan | Group tt361

GloVe vs Word2Vec vs FastText

Run:
    python -m pip install -r requirements.txt
    # Optional, only if supported: python -m pip install glove_python_binary
    python compare_embeddings.py

The preferred implementation uses the glove package (glove_python_binary
or glove_python). If the old package is incompatible with the installed
Python version, the program uses a custom PyTorch implementation of the
same weighted GloVe loss. If necessary, install torch before running it.

The program downloads the full Brown corpus with NLTK. It adds six groups
of manually constructed test sentences and uses the exact same corpus
for all three models. Original Group 1-6 sentences were not available, so
the replacement groups are defined explicitly at the top of the script.

All three models use vector size 100, context window 5, 10 epochs and
minimum word count 1. GloVe uses learning rate 0.05.

The program records four experiments:
1. In-vocabulary and out-of-vocabulary behavior.
2. Similarities of three rare/common word pairs.
3. Top five related words for teaching and computation.
4. Two analogy queries.

It saves the trained models during execution and writes comparison.csv.
The submission includes the saved GloVe vectors and comparison results.
Word2Vec and FastText were both trained for the comparison but their large
model files are not included; the script can reproduce them. If a proposed OOV
word already appears in Brown, it is reported as in-vocabulary rather than
incorrectly labeled as unseen.

For FastText, character subword vectors may allow an unseen word's vector
to be computed. Word2Vec and GloVe require the word in the vocabulary.
Numeric similarity results are obtained by executing the model comparison,
not filled in manually.

Colab execution (17 December 2026)
--------------------------------
The Brown corpus with the replacement sentences contains 56,845 sentences.
The original glove package was unavailable in Colab, so the PyTorch GloVe
objective was used. All 10 epochs completed; the measured loss decreased
from 0.032977 to 0.005816. All three models completed the four experiments.
FastText produced vectors for all four genuinely unseen test words, while
Word2Vec and GloVe did not. The fifth test word, unnaturally, was known to
all three. FastText gave computing and quickly as the first analogy results.
For the three rare-word pairs, it also gave the highest cosine similarities;
GloVe gave weaker results with this corpus and these training settings.
See comparison.csv and comparison_results.txt for actual output.

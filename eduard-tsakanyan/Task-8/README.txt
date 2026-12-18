Lab 8 | Topic discovery using LDA
Eduard Tsakanyan, TT361

Three main programs:
  train.py        - preprocess 1,000 20 Newsgroups documents; learn ten
                    topics, using 15 passes and automatic alpha and eta.
  label_topics.py - display the 20 highest-weight terms of each topic;
                    enter descriptive names and save the JSON mapping.
  inference.py    - report three most probable topics and five associated
                    terms for each of the five required examples.

The folder models/ includes the existing trained LDA and its dictionary.
The training and inference logs are retained from the prior run of
the same implementation and corpus, not from a new independent training run.
summarize_topics.py reads those logs and computes the gap between the
two most probable topics for each example.

To review results without installing ML libraries:
    python summarize_topics.py

To execute inference or retrain (internet and dependencies required):
    python -m pip install -r requirements.txt
    python inference.py
    # For fresh training, run the following three commands in order:
    python train.py
    python label_topics.py
    python inference.py

The saved training used 1,000 documents and a vocabulary of 2,544.
The topic predictions are probabilistic, not measured accuracy.
Several topics mix unrelated terms, so a large posterior probability
does not always mean the chosen topic is a good semantic match.

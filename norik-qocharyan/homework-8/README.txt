NATURAL LANGUAGE PROCESSING — LAB 8
Norik Qocharyan | Group tt361

LDA Topic Modeling

Run these commands in order:
    python -m pip install -r requirements.txt
    python train.py
    python label_topics.py
    python inference.py

The training script downloads the 20 Newsgroups training set and uses
the first 1000 documents (with headers, footers and quoted text removed).
It builds a dictionary, filters extreme document frequencies, converts the
documents to bag-of-words and trains LDA with 10 topics and 15 passes.
It saves the model/dictionary and prints 15 words per topic.

The labeling script shows 20 words and probabilities for each topic.
Enter a descriptive name based on the words; Enter leaves the default name.
It saves the names in models/topic_labels.json.

The inference script runs the five required input texts, prints the top
three named topics and their probabilities, and gives five words per topic.

The trained model, dictionary and labels are included in models/.
To test the saved model, run inference.py without repeating training.
To reproduce the training, internet access and the dependencies are required.
The notebook provides the same workflow.

Colab execution (17 December 2026): 1000 documents, 2544 dictionary words,
10 topics. The training, labeling and five inference examples completed.
See training_results.txt, labeling_results.txt and inference_results.txt.
The basketball example was assigned Games and current affairs (83.13%).
The exoplanet example was assigned that same topic (70.24%), illustrating
that the unsupervised topics are mixed and may not match an expected category.
These topic probabilities are not classification accuracy.

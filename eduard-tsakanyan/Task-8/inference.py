# Eduard Tsakanyan, TT361
# Lab 8: classify documents with trained LDA
import json
from gensim import corpora
from gensim.models import LdaModel
from train import MODELS, preprocess

SAMPLES = [
    "The new graphics card delivers amazing performance for gaming. The GPU can handle 4K resolution easily with ray tracing enabled. Gamers will love the improved frame rates.",
    "Scientists discovered a new exoplanet orbiting a distant star in the habitable zone. The research team published their findings in Nature journal. This discovery could provide insights into planetary formation.",
    "The basketball team won the championship after an incredible final game. The players celebrated with fans in the stadium. It was the team's first title in twenty years.",
    "Congress passed a new bill regarding healthcare reform. The president is expected to sign the legislation next week. The policy will affect millions of citizens across the country.",
    "I love cooking Italian food at home. Pasta carbonara and margherita pizza are my favorite dishes to make. Fresh ingredients make all the difference in authentic recipes."
]

def load():
    model = LdaModel.load(str(MODELS / 'lda.model'))
    dictionary = corpora.Dictionary.load(str(MODELS / 'dictionary.gensim'))
    labels = json.loads((MODELS / 'topic_labels.json').read_text(encoding='utf-8'))
    return model, dictionary, labels

def classify(text, model, dictionary, labels):
    bow = dictionary.doc2bow(preprocess(text))
    distribution = model.get_document_topics(bow, minimum_probability=0.0)
    top = sorted(distribution, key=lambda item: item[1], reverse=True)[:3]
    print(f'\nDocument: {text[:160]}')
    if not bow:
        print('Warning: no known words; probabilities reflect the model prior.')
    results = []
    for topic, probability in top:
        name = labels[str(topic)]
        words = [word for word, _ in model.show_topic(topic, topn=5)]
        print(f'{name}: {probability:.2%} | {", ".join(words)}')
        results.append((name, probability, words))
    return results

def main():
    model, dictionary, labels = load()
    print('Loaded topics:')
    for topic, name in labels.items():
        print(f'{topic}: {name}')
    for text in SAMPLES:
        classify(text, model, dictionary, labels)

if __name__ == '__main__':
    main()

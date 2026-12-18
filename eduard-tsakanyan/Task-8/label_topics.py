# Eduard Tsakanyan, TT361
# Lab 8: assign names to LDA topics
import json
from gensim import corpora
from gensim.models import LdaModel
from train import MODELS

def label_topics():
    model = LdaModel.load(str(MODELS / 'lda.model'))
    dictionary = corpora.Dictionary.load(str(MODELS / 'dictionary.gensim'))
    print(f'Loaded {model.num_topics} topics and {len(dictionary)} words.')
    labels = {}
    for topic in range(model.num_topics):
        print(f'\nTopic {topic}:')
        print(', '.join(f'{word} ({prob:.4f})'
                        for word, prob in model.show_topic(topic, topn=20)))
        name = input('Enter topic name (Enter to skip): ').strip()
        labels[str(topic)] = name or f'Topic {topic}'
    (MODELS / 'topic_labels.json').write_text(json.dumps(labels, indent=2), encoding='utf-8')
    print('\nTopic names:')
    for topic, name in labels.items():
        print(f'{topic}: {name}')
    return labels

if __name__ == '__main__':
    label_topics()

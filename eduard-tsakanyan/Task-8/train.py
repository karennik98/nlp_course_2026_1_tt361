# Eduard Tsakanyan, TT361
# Lab 8: LDA training
from pathlib import Path
from gensim import corpora
from gensim.models import LdaModel
from gensim.parsing.preprocessing import STOPWORDS
from gensim.utils import simple_preprocess
from sklearn.datasets import fetch_20newsgroups

HERE = Path(__file__).resolve().parent
MODELS = HERE / 'models'

def preprocess(text):
    return [word for word in simple_preprocess(text, deacc=True, min_len=3, max_len=100)
            if word not in STOPWORDS]

def train():
    dataset = fetch_20newsgroups(subset='train', remove=('headers', 'footers', 'quotes'),
                                 shuffle=True, random_state=42)
    docs = [preprocess(text) for text in dataset.data[:1000]]
    dictionary = corpora.Dictionary(docs)
    dictionary.filter_extremes(no_below=5, no_above=0.5, keep_n=None)
    corpus = [dictionary.doc2bow(doc) for doc in docs]
    model = LdaModel(corpus=corpus, id2word=dictionary, num_topics=10,
                     passes=15, alpha='auto', eta='auto', random_state=42)
    MODELS.mkdir(exist_ok=True)
    model.save(str(MODELS / 'lda.model'))
    dictionary.save(str(MODELS / 'dictionary.gensim'))
    print(f'Documents: {len(docs)}, vocabulary: {len(dictionary)}')
    for topic in range(model.num_topics):
        words = ', '.join(word for word, _ in model.show_topic(topic, topn=15))
        print(f'Topic {topic}: {words}')
    return model

if __name__ == '__main__':
    train()

from gensim.models import KeyedVectors

model = KeyedVectors.load('glove_vectors.kv')
print('Original:', model.most_similar('teaching', topn=5))

centered = KeyedVectors(vector_size=model.vector_size)
centered.add_vectors(model.index_to_key, model.vectors - model.vectors.mean(axis=0))
print('Centered:', centered.most_similar('teaching', topn=5))
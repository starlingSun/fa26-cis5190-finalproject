import numpy as np
import torch
from sklearn.feature_extraction.text import HashingVectorizer
from scipy.sparse import hstack


FEATURES = 2 ** 16


def vectorize(texts):
    texts = [str(text) for text in texts]

    # use word and character ngrams
    word_vectorizer = HashingVectorizer(
        n_features=FEATURES,
        ngram_range=(1, 2),
        alternate_sign=False,
        norm='l2',
        token_pattern=r'(?u)\b\w+\b',
    )
    char_vectorizer = HashingVectorizer(
        analyzer='char',
        n_features=FEATURES,
        ngram_range=(3, 5),
        alternate_sign=False,
        norm='l2',
    )
    words = word_vectorizer.transform(texts)
    chars = char_vectorizer.transform(texts)
    return hstack((words, chars), format='csr')


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(FEATURES * 2, 1)

    def predict(self, batch):
        # apply the same features used in training
        X = vectorize(batch)
        weight = self.linear.weight.detach().cpu().numpy().reshape(-1)
        bias = self.linear.bias.detach().cpu().numpy().item()
        scores = np.asarray(X @ weight).reshape(-1) + bias
        return (scores >= 0).astype(int).tolist()


def get_model():
    return Model()

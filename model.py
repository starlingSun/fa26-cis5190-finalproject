import numpy as np
import torch
from scipy.sparse import hstack
from sklearn.feature_extraction.text import HashingVectorizer


FEATURES = 2 ** 16
CHAR_RANGES = [(3, 5), (3, 6), (2, 5)]


def vectorize(texts, mode=0):
    texts = [str(text) for text in texts]

    # extract fixed word and character features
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
        ngram_range=CHAR_RANGES[int(mode)],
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
        self.register_buffer('feature_mode', torch.tensor(0, dtype=torch.long))

    def predict(self, batch):
        # apply the feature settings saved with model weights
        X = vectorize(batch, int(self.feature_mode.item()))
        weight = self.linear.weight.detach().cpu().numpy().reshape(-1)
        bias = self.linear.bias.detach().cpu().numpy().item()
        scores = np.asarray(X @ weight).reshape(-1) + bias
        return (scores >= 0).astype(int).tolist()


def get_model():
    return Model()

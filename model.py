"""CPU inference using three hashed text representations and headline style."""
import numpy as np
import torch
from sklearn.feature_extraction.text import HashingVectorizer, ENGLISH_STOP_WORDS

DIM = 2 ** 18
STYLE_DIM = 13 + 18 + 12 + 8


def transforms():
    return [HashingVectorizer(n_features=DIM, alternate_sign=False, norm=None,
                              token_pattern=r'(?u)\b\w+\b', ngram_range=(1, 2), binary=True),
            HashingVectorizer(n_features=DIM, alternate_sign=False, norm='l2',
                              analyzer='char', ngram_range=(3, 5), lowercase=False),
            HashingVectorizer(n_features=DIM, alternate_sign=False, norm='l2',
                              analyzer='char_wb', ngram_range=(3, 5), lowercase=False)]


def style_features(texts):
    rows = []
    for text in texts:
        w = text.split()
        n = max(1, len(w))
        lens = [len(x) for x in w]
        base = [len(w), len(text), sum(lens)/n, max(lens, default=0),
                     sum(x in ENGLISH_STOP_WORDS for x in w)/n,
                     sum(len(x) <= 2 for x in w)/n,
                     sum(len(x) >= 8 for x in w)/n,
                     len(set(w))/n, sum(x.endswith('s') for x in w)/n,
                     sum(x.endswith('ed') for x in w)/n,
                     sum(x.endswith('ing') for x in w)/n,
                     sum(x in ('a','an','the') for x in w)/n,
                     sum(x in ('to','of','in','on','at','for','with','by','from') for x in w)/n]
        # Length buckets, stopword positions, and token-length distribution.
        base += [float(len(w) == k) for k in range(1, 17)] + [float(len(w) >= 17), float(len(w) <= 4)]
        base += [float(i < len(w) and w[i] in ENGLISH_STOP_WORDS) for i in range(6)]
        base += [float(i < len(w) and w[-1-i] in ENGLISH_STOP_WORDS) for i in range(6)]
        base += [sum(len(x) == k for x in w)/n for k in range(1, 8)] + [float(np.std(lens)) if lens else 0.]
        rows.append(base)
    return np.asarray(rows, dtype=np.float64).reshape(-1, STYLE_DIM)


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('coef', torch.zeros(3, DIM))
        self.register_buffer('intercept', torch.zeros(4))
        self.register_buffer('style_coef', torch.zeros(STYLE_DIM))
        self.register_buffer('blend', torch.zeros(4))
        self.register_buffer('threshold', torch.zeros(()))
        self.vectorizers = transforms()

    def decision_function(self, batch):
        texts = [str(x) for x in batch]
        if not texts:
            return np.empty(0)
        coef = self.coef.detach().cpu().numpy()
        bias = self.intercept.detach().cpu().numpy()
        parts = [v.transform(texts).dot(coef[i]) + bias[i]
                 for i, v in enumerate(self.vectorizers)]
        parts.append(style_features(texts).dot(self.style_coef.detach().cpu().numpy()) + bias[3])
        return np.column_stack(parts).dot(self.blend.detach().cpu().numpy()) - float(self.threshold)

    def predict(self, batch):
        return ['NBC' if v >= 0 else 'Fox News' for v in self.decision_function(batch)]

    def forward(self, batch):
        scores = torch.as_tensor(self.decision_function(batch), dtype=torch.float32)
        return torch.stack((-scores, scores), dim=1)


def get_model():
    return Model()

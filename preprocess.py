import re
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd


def extract_headline(url):
    path = urlsplit(str(url).strip()).path
    slug = unquote(path.rstrip('/').split('/')[-1]).lower()
    slug = re.sub(r'\.(?:html?|aspx?)$', '', slug)

    # remove any word containing a digit
    words = re.findall(r'[a-z0-9]+', slug)
    words = [word for word in words if not any(c.isdigit() for c in word)]
    return ' '.join(words)


def get_label(url):
    host = urlsplit(str(url).strip()).hostname or ''
    if host == 'foxnews.com' or host.endswith('.foxnews.com'):
        return 0
    if host == 'nbcnews.com' or host.endswith('.nbcnews.com'):
        return 1
    return None


def prepare_data(csv_path: str):
    data = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    if 'url' not in data.columns:
        raise ValueError('input csv must contain a url column')

    # preserve input order and row count
    urls = data['url'].tolist()
    X = np.asarray([extract_headline(url) for url in urls], dtype=object)
    labels = [get_label(url) for url in urls]
    y = labels if all(label is not None for label in labels) else []
    return X, y

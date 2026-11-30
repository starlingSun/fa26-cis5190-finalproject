"""Normalize URLs to the headline-only leaderboard format."""
import re
from urllib.parse import unquote, urlsplit
import pandas as pd


def get_label(url):
    host = (urlsplit(str(url)).hostname or '').lower()
    if host in ('foxnews.com', 'www.foxnews.com'):
        return 0
    if host in ('nbcnews.com', 'www.nbcnews.com'):
        return 1
    return None


def extract_headline(url):
    path = urlsplit(str(url).strip()).path.rstrip('/')
    slug = unquote(path.rsplit('/', 1)[-1]).lower()
    return ' '.join(w for w in re.split(r'[-\s_]+', slug)
                    if w and not re.search(r'\d', w))


def prepare_data(csv_path):
    urls = pd.read_csv(csv_path, dtype=str, keep_default_na=False)['url'].tolist()
    labels = [get_label(u) for u in urls]
    return [extract_headline(u) for u in urls], labels if all(y is not None for y in labels) else []

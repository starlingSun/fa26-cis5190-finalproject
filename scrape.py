import argparse
import csv
import datetime as dt
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict, deque
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit

import requests
from preprocess import extract_headline, get_label

ROOT = Path(__file__).resolve().parent
UA = 'CIS5190StudentNewsResearch/1.0'
HOSTS = ['www.foxnews.com', 'www.nbcnews.com']
NAMES = ['Fox News', 'NBC News']
FOX_SECTIONS = ('politics', 'us', 'world', 'media', 'sports', 'entertainment',
                'health', 'lifestyle', 'tech', 'science', 'opinion',
                'food-drink', 'travel', 'live-news')
NBC_SECTIONS = ('politics', 'news/us-news', 'world', 'health', 'business',
                'science', 'sports', 'pop-culture', 'tech', 'now',
                'nightly-news', 'meet-the-press', 'select', 'dateline')


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            href = dict(attrs).get('href')
            if href:
                self.links.append(href)


def canonical(url):
    """Keep only supported article hosts and remove tracking parameters."""
    try:
        p = urlsplit(url)
        label = get_label(url)
        if p.scheme not in ('http', 'https') or label is None:
            return None
        if p.username or p.password or p.port is not None:
            return None
        return urlunsplit(('https', HOSTS[label], p.path.rstrip('/'), '', ''))
    except ValueError:
        return None


def article(url):
    """Recognize likely article pages, not section or navigation pages."""
    parts = urlsplit(url).path.strip('/').split('/')
    label = get_label(url)
    if len(parts) < 2 or len(extract_headline(url).split()) < 3:
        return False
    if label == 0:
        return len(parts) == 2 and parts[0] in FOX_SECTIONS
    if label == 1:
        return bool(re.search(r'-(?:rcna|ncna|n)\d+$|-\d{7,}$', parts[-1]))
    return False


def category(url):
    parts = urlsplit(url).path.strip('/').split('/')
    if parts[0] == 'news' and len(parts) > 2:
        return parts[1]
    return parts[0]


class Robots:
    """Conservative robots policy: honor matching disallows and delays."""
    def __init__(self, text):
        self.rules = []
        self.sitemaps = []
        self.delay = 0.0
        agents = []
        seen_rule = False
        for line in text.splitlines():
            key, sep, value = line.split('#', 1)[0].partition(':')
            if not sep:
                continue
            key, value = key.strip().lower(), value.strip()
            if key == 'sitemap':
                self.sitemaps.append(value)
            elif key == 'user-agent':
                if seen_rule:
                    agents, seen_rule = [], False
                agents.append(value.lower())
            elif key in ('allow', 'disallow', 'crawl-delay', 'request-rate'):
                seen_rule = True
                if not any(a and (a == '*' or a in UA.lower()) for a in agents):
                    continue
                if key == 'disallow' and value:
                    end = value.endswith('$')
                    pattern = re.escape(value[:-1] if end else value)
                    pattern = pattern.replace(r'\*', '.*')
                    self.rules.append(re.compile('^' + pattern + ('$' if end else '')))
                elif key in ('crawl-delay', 'request-rate'):
                    try:
                        if key == 'request-rate':
                            n, seconds = value.split('/')
                            value = float(seconds) / float(n)
                        self.delay = max(self.delay, float(value))
                    except (ValueError, ZeroDivisionError):
                        pass

    def allows(self, url):
        p = urlsplit(url)
        target = p.path or '/'
        if p.query:
            target += '?' + p.query
        return not any(rule.search(target) for rule in self.rules)


class Crawler:
    def __init__(self, delay):
        self.delay = max(2.0, delay)
        self.session = requests.Session()
        self.session.headers['User-Agent'] = UA
        self.policies = {}
        self.blocked = set()

    def request(self, url, delay):
        host = urlsplit(url).hostname
        if host in self.blocked:
            return None
        for attempt in range(3):
            time.sleep(delay * (attempt + 1))
            try:
                r = self.session.get(url, timeout=20, allow_redirects=False)
                if r.status_code in (401, 403, 429):
                    self.blocked.add(host)
                    print('Access denied or rate limited:', url, r.status_code)
                    return None
                if r.status_code not in (500, 502, 503, 504):
                    return r
            except requests.RequestException as error:
                print('Request failed:', url, error)
        return None

    def policy(self, host):
        if host not in self.policies:
            r = self.request('https://' + host + '/robots.txt', self.delay)
            policy = None
            if r is not None:
                if r.status_code == 404:
                    policy = Robots('')
                elif r.status_code == 200 and '<html' not in r.text.lower():
                    policy = Robots(r.text)
            self.policies[host] = policy
        return self.policies[host]

    def fetch(self, url):
        host = urlsplit(url).hostname
        policy = self.policy(host)
        if policy is None or not policy.allows(url):
            print('Robots unavailable or denied:', url)
            return None
        r = self.request(url, max(self.delay, policy.delay))
        if r is not None and r.status_code == 200:
            return r.text
        return None


def parse_page(text):
    """Return article links and nested XML sitemap URLs separately."""
    try:
        root = ET.fromstring(text)
        kind = root.tag.split('}')[-1]
        if kind in ('urlset', 'sitemapindex'):
            links = []
            for item in root:
                for child in item:
                    if child.tag.split('}')[-1] == 'loc' and child.text:
                        links.append(child.text.strip())
            return (links, []) if kind == 'urlset' else ([], links)
    except ET.ParseError:
        pass
    parser = Links()
    parser.feed(text)
    return parser.links, []


def load_starter(path):
    urls, headlines = set(), set()
    with open(path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            url = canonical(row['url'])
            if url:
                urls.add(url)
                headlines.add(extract_headline(url))
    return urls, headlines


def collect(crawler, source, args, seen_urls, seen_headlines):
    host = HOSTS[source]
    base = 'https://' + host
    sections = FOX_SECTIONS if source == 0 else NBC_SECTIONS
    pages = [base + '/' + section for section in sections]
    policy = crawler.policy(host)
    if policy is None:
        return []
    # Prefer official sitemaps over guessing article addresses.
    if source == 0:
        end = dt.date.fromisoformat(args.end_date)
        months = ('january february march april may june july august '
                  'september october november december').split()
        for i in range(args.days):
            d = end - dt.timedelta(days=i)
            pages.append(f'{base}/html-sitemap/{d.year}/{months[d.month-1]}/{d.day}')
    else:
        pages += [base + '/sitemap/nbcnews/sitemap-news',
                  base + '/sitemap/nbcnews/sitemap-index']
    pages += policy.sitemaps
    queue = deque(pages)
    visited, rows = set(), []
    counts = Counter()
    while queue and len(visited) < args.max_pages:
        if len(rows) >= args.max_per_source or host in crawler.blocked:
            break
        page = queue.popleft()
        p = urlsplit(page)
        if p.scheme != 'https' or p.netloc != host or page in visited:
            continue
        visited.add(page)
        text = crawler.fetch(page)
        if text is None:
            continue
        links, nested = parse_page(text)
        queue.extend(sorted(set(nested), reverse=True))
        for href in links:
            url = canonical(urljoin(page, href))
            if not url or get_label(url) != source or not article(url):
                continue
            if not policy.allows(url):
                continue
            headline = extract_headline(url)
            group = category(url)
            if url in seen_urls or headline in seen_headlines:
                continue
            if counts[group] >= args.max_per_category:
                continue
            seen_urls.add(url)
            seen_headlines.add(headline)
            counts[group] += 1
            rows.append({'url': url, 'collection_page': page,
                         'collected_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
                         'category': group})
            if len(rows) >= args.max_per_source:
                break
        print(NAMES[source], len(rows), page)
    print('Candidate category counts:', dict(counts))
    return rows


def diverse_sample(rows, n):
    """Select across categories in round-robin order."""
    groups = defaultdict(deque)
    for row in rows:
        groups[row['category']].append(row)
    result = []
    while len(result) < n:
        for name in sorted(groups):
            if groups[name] and len(result) < n:
                result.append(groups[name].popleft())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--starter', default=str(ROOT / 'data' / 'url_train.csv'))
    parser.add_argument('--out', default=str(ROOT / 'data' / 'extra_links.csv'))
    parser.add_argument('--days', type=int, default=30)
    parser.add_argument('--end-date', default=dt.date.today().isoformat())
    parser.add_argument('--delay', type=float, default=2.0)
    parser.add_argument('--max-per-source', type=int, default=1000)
    parser.add_argument('--max-per-category', type=int, default=250)
    parser.add_argument('--max-pages', type=int, default=100)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if min(args.days, args.max_per_source, args.max_per_category, args.max_pages) < 1:
        parser.error('Collection limits must be positive.')
    if Path(args.out).exists() and not args.overwrite:
        parser.error('Output exists. Back it up or use --overwrite.')
    urls, headlines = load_starter(args.starter)
    crawler = Crawler(args.delay)
    try:
        fox = collect(crawler, 0, args, urls, headlines)
        nbc = collect(crawler, 1, args, urls, headlines)
    finally:
        crawler.session.close()
    n = min(len(fox), len(nbc))
    if n == 0:
        raise SystemExit('One source is empty; no output written. Check access.')
    rows = diverse_sample(fox, n) + diverse_sample(nbc, n)
    with open(args.out, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['url', 'collection_page',
                                             'collected_at_utc', 'category'])
        writer.writeheader()
        writer.writerows(rows)
    for source in (0, 1):
        print(NAMES[source], n, dict(Counter(row['category'] for row in rows
                                             if get_label(row['url']) == source)))
    print('Saved', len(rows), 'unique additional links to', args.out)


if __name__ == '__main__':
    main()
import argparse
import csv
import json
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.request import Request, urlopen
from urllib.robotparser import RobotFileParser

from preprocess import extract_headline, get_label


SEEDS = {
    0: [
        'https://www.foxnews.com/',
        'https://www.foxnews.com/politics',
        'https://www.foxnews.com/us',
        'https://www.foxnews.com/world',
        'https://www.foxnews.com/media',
        'https://www.foxnews.com/health',
        'https://www.foxnews.com/sports',
    ],
    1: [
        'https://www.nbcnews.com/',
        'https://www.nbcnews.com/politics',
        'https://www.nbcnews.com/us-news',
        'https://www.nbcnews.com/world',
        'https://www.nbcnews.com/business',
        'https://www.nbcnews.com/health',
        'https://www.nbcnews.com/tech-media',
    ],
}
USER_AGENT = 'CIS5190CourseProject/1.0'


class LinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            href = dict(attrs).get('href')
            if href:
                self.links.append(href)


def allowed_rules(host):
    address = f'https://{host}/robots.txt'
    try:
        request = Request(address, headers={'User-Agent': USER_AGENT})
        with urlopen(request, timeout=15) as response:
            rules = response.read().decode('utf-8', errors='replace')
    except HTTPError as error:
        if error.code == 404:
            print(f'robots.txt missing at {host}; check site terms before crawling')
        else:
            print(f'cannot verify robots.txt for {host}: {error}')
        return None
    except (URLError, TimeoutError) as error:
        print(f'cannot verify robots.txt for {host}: {error}')
        return None
    parser = RobotFileParser()
    parser.parse(rules.splitlines())
    return parser


def article_candidate(url, label, host):
    parts = urlsplit(url)
    if parts.scheme not in ('http', 'https') or parts.hostname != host:
        return False
    if get_label(url) != label:
        return False
    pieces = [part for part in parts.path.split('/') if part]
    if len(pieces) < 2 or len(pieces[-1]) < 25:
        return False
    if any(piece in {'video', 'videos', 'live', 'search', 'shows'}
           for piece in pieces[:-1]):
        return False
    return len(extract_headline(url).split()) >= 5


def collect(seed_urls, label, target, pause):
    host = urlsplit(seed_urls[0]).hostname
    robots = allowed_rules(host)
    if robots is None:
        return [], {'status': 'robots unavailable', 'visited': 0}

    found = {}
    visited = 0
    errors = []
    for seed in seed_urls:
        if not robots.can_fetch(USER_AGENT, seed):
            print(f'disallowed: {seed}')
            continue
        try:
            request = Request(seed, headers={'User-Agent': USER_AGENT})
            with urlopen(request, timeout=20) as response:
                html = response.read(3_000_000).decode('utf-8', errors='replace')
            parser = LinkParser()
            parser.feed(html)
            visited += 1
            for href in parser.links:
                absolute = urljoin(seed, href)
                parts = urlsplit(absolute)
                absolute = urlunsplit((parts.scheme, parts.netloc,
                                       parts.path, '', ''))
                if not article_candidate(absolute, label, host):
                    continue
                if not robots.can_fetch(USER_AGENT, absolute):
                    continue
                found[absolute] = None
                if len(found) >= target:
                    break
        except HTTPError as error:
            errors.append(f'{seed}: HTTP {error.code}')
            print(errors[-1])
            if error.code in (403, 429):
                print('access restricted; stopping this source')
                break
        except (URLError, TimeoutError, ValueError) as error:
            errors.append(f'{seed}: {error}')
            print(errors[-1])
        finally:
            time.sleep(max(pause, robots.crawl_delay(USER_AGENT) or 0))
        if len(found) >= target:
            break
    return sorted(found), {'status': 'finished', 'visited': visited,
                           'errors': errors}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='scraped_urls.csv')
    parser.add_argument('--per-source', type=int, default=150)
    parser.add_argument('--pause', type=float, default=3.0)
    args = parser.parse_args()
    if args.pause < 2.0:
        parser.error('use a pause of at least 2 seconds')

    rows = []
    report = {'collected_at_utc': datetime.now(timezone.utc).isoformat(),
              'requested_per_source': args.per_source,
              'pause_seconds': args.pause, 'sources': {}}
    for label, seeds in SEEDS.items():
        urls, stats = collect(seeds, label, args.per_source, args.pause)
        rows.extend({'url': url} for url in urls)
        stats['collected_links'] = len(urls)
        report['sources']['fox' if label == 0 else 'nbc'] = stats
        print(f'{"fox" if label == 0 else "nbc"}: {len(urls)} links')

    with open(args.output, 'w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=['url'])
        writer.writeheader()
        writer.writerows(rows)
    with open(args.output + '.report.json', 'w', encoding='utf-8') as file:
        json.dump(report, file, indent=2)
    print(f'saved {len(rows)} links to {args.output}')


if __name__ == '__main__':
    main()

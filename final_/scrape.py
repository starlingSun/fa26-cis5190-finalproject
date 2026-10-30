import argparse
import csv
import time
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen
from urllib.robotparser import RobotFileParser

from preprocess import extract_headline, get_label


SEEDS = {
    'fox': [
        'https://www.foxnews.com/',
        'https://www.foxnews.com/politics',
        'https://www.foxnews.com/us',
        'https://www.foxnews.com/world',
    ],
    'nbc': [
        'https://www.nbcnews.com/',
        'https://www.nbcnews.com/politics',
        'https://www.nbcnews.com/us-news',
        'https://www.nbcnews.com/world',
    ],
}
USER_AGENT = 'CIS5190StudentProject/1.0'


class LinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            href = dict(attrs).get('href')
            if href:
                self.links.append(href)


def crawl_site(seeds, label, target, pause):
    host = urlsplit(seeds[0]).hostname
    robots = RobotFileParser()
    robots.set_url(f'https://{host}/robots.txt')
    try:
        robots.read()
    except Exception as error:
        print(f'cannot read robots.txt for {host}: {error}')
        return []

    found = set()
    for url in seeds:
        if not robots.can_fetch(USER_AGENT, url):
            print(f'skipping disallowed page: {url}')
            continue
        try:
            request = Request(url, headers={'User-Agent': USER_AGENT})
            with urlopen(request, timeout=15) as response:
                page = response.read().decode('utf-8', errors='replace')
            parser = LinkParser()
            parser.feed(page)

            # collect article links from permitted pages
            for href in parser.links:
                link = urljoin(url, href).split('#')[0].split('?')[0]
                if get_label(link) != label:
                    continue
                if len(extract_headline(link).split()) < 4:
                    continue
                if not robots.can_fetch(USER_AGENT, link):
                    continue
                found.add(link)
                if len(found) >= target:
                    return sorted(found)
        except Exception as error:
            print(f'failed to fetch {url}: {error}')
        finally:
            time.sleep(pause)
    return sorted(found)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='scraped_urls.csv')
    parser.add_argument('--per-source', type=int, default=50)
    parser.add_argument('--pause', type=float, default=2.0)
    args = parser.parse_args()

    urls = []
    for name, seeds in SEEDS.items():
        label = 0 if name == 'fox' else 1
        links = crawl_site(seeds, label, args.per_source, args.pause)
        urls.extend(links)
        print(f'{name}: {len(links)} article links')

    with open(args.output, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['url'])
        writer.writerows([[url] for url in urls])
    print(f'saved {len(urls)} links to {args.output}')


if __name__ == '__main__':
    main()

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from preprocess import extract_headline, get_label


def read_links(path, origin):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)

    if 'url' not in df.columns:
        raise ValueError(f'missing url column in {path}')

    df = df[['url']].copy()
    df['url'] = df['url'].str.strip()
    df['headline'] = df['url'].map(extract_headline)
    df['label'] = df['url'].map(get_label)
    df['origin'] = origin

    df = df[df['headline'].str.len() > 0]
    df = df[df['label'].notna()].copy()
    df['label'] = df['label'].astype(int)
    df['source'] = df['label'].map({
        0: 'Fox News',
        1: 'NBC News'
    })

    return df


def clean(data):
    # Remove headlines with conflicting labels.
    counts = data.groupby('headline')['label'].nunique()
    conflicts = counts[counts > 1].index
    data = data[~data['headline'].isin(conflicts)]

    return data.drop_duplicates(
        subset='headline'
    ).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--starter', default='url_train.csv')
    parser.add_argument('--scraped', default='scraped_urls.csv')
    parser.add_argument('--output', default='hf_dataset')
    args = parser.parse_args()

    starter = read_links(args.starter, 'starter')
    starter = clean(starter)

    train, valid = train_test_split(
        starter,
        test_size=0.2,
        random_state=42,
        stratify=starter['label']
    )

    scraped = read_links(args.scraped, 'scraped')

    # Remove headlines already in the starter dataset.
    scraped = scraped[~scraped['headline'].isin(starter['headline'])]
    scraped = clean(scraped)

    # Add scraped data to the training set only.
    train = pd.concat([train, scraped], ignore_index=True)
    train = clean(train)
    valid = valid.sort_values('headline').reset_index(drop=True)

    assert set(train['headline']).isdisjoint(valid['headline'])

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    columns = ['url', 'headline', 'label', 'source', 'origin']
    train[columns].to_csv(output / 'train.csv', index=False)
    valid[columns].to_csv(output / 'validation.csv', index=False)

    stats = {
        'starter_unique': len(starter),
        'new_scraped_unique': len(scraped),
        'train_rows': len(train),
        'validation_rows': len(valid),
        'train_label_counts': train['source'].value_counts().to_dict(),
        'scraped_label_counts': scraped['source'].value_counts().to_dict()
    }

    with open(output / 'collection_report.json', 'w',
              encoding='utf-8') as f:
        json.dump(stats, f, indent=2)

    print(json.dumps(stats, indent=2))

    if len(scraped) == 0:
        print('warning: no new scraped headlines were retained')


if __name__ == '__main__':
    main()

# CIS519_fp(News source classification)

## Setup

```bash
pip install -r requirements.txt
```

## Data

We used the original 4,800 URLs and collected 16 additional
links (8 Fox News and 8 NBC). After removing duplicates,
we had 4,686 examples.

links and their sources are in `extra_links.csv`.

To collect data:

```bash
python scrape.py --days 60 --max-per-source 2000 --out scraped_links.csv
```

Check the websites' scraping policies before collecting data.

## Training

```bash
python train.py
```

To include newly scraped links:

```bash
python train.py --extra extra_links.csv scraped_links.csv
```

We used a stratified train/validation/test split with seed 42.
The additional data was only added to the training set.

We experimented with word and character n-grams, NB weighting,
logistic regression and headline style features.

The final model was retrained on all labeled data.

- `model.pt`: final model
- `evaluated_model.pt`: model used for internal test evaluation
- `metrics.json`: evaluation results

## Testing

```bash
python verify.py
python verify.py --weights model.pt
python verify.py --weights model.pt --demo
python plot_results.py
```

`verify.py` is for local testing. The official evaluator
and baseline still need to be run.

## Hugging Face Dataset

- `dataset.csv`
- with training, validation, and holdout test data
- link: https://huggingface.co/datasets/StarlingCIS/CIS519-news-group202101

## Leaderboard

- `model.py`
- `preprocess.py`
- `model.pt`

Use the assigned group ID and alias.

## Gradescope

- GitHub repository or ZIP
- 5-page report
- Hugging Face dataset link
- Video (10 minutes max, all three members present)

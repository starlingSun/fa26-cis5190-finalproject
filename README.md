# CIS 5190: News Source Classification

Predict Fox News or NBC News from the headline portion of an article URL.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

- `data/url_train.csv`: 4,800 starter URLs.
- `data/extra_links.csv`: 10,000 additional URLs, split equally between outlets.
- `data/dataset.csv`: 14,670 cleaned examples with labels and split assignments.

To collect new links:

```bash
python scrape.py --days 60 --max-per-source 2000 --out data/new_scraped_links.csv
```

## Evaluate the retained model

```bash
python eval_project_b.py --model model.py --preprocess preprocess.py --weights results/evaluated_model.pt --csv results/heldout_predictions.csv
```

This evaluates the retained internal-test checkpoint; no training is needed.
The root `model.pt` uses all labeled data and has no independent accuracy estimate
on those same rows. The internal holdout has been reused during development.

## Retrain (optional)

```bash
OMP_NUM_THREADS=2 python train.py

# Evaluate this new training run, rather than the retained checkpoint above.
python eval_project_b.py --model model.py --preprocess preprocess.py --weights results/training_run/evaluated_model.pt --csv results/training_run/heldout_predictions.csv
```

Training reads `results/training_config.json` and creates
`results/training_run/`. This is a separate run of the same model, not a
different architecture. It does not overwrite the root weights or retained
evaluation files. The generated directory can be deleted after checking the run.

## Baseline comparison and plots

```bash

# Refit the official baseline on the same splits for comparison.
python compare_baseline.py

# Generate the baseline comparison chart and headline-length analysis.
python plot_results.py
```

Official baseline source is preserved in `official_baseline/`.
The comparison retrains its architecture with the official five-epoch defaults;
it does not treat the provided checkpoint as an independent test model.
Results are in `results/official_baseline/`.
Comparison and plotting use the retained evaluation files in `results/`, not a
new run in `results/training_run/`.

# CIS_5190 News Classification

## Run

```bash
pip install -r requirements.txt
python -m unittest test_preprocess.py
python scrape.py --per-source 50 --output scraped_urls.csv
python train.py --train url_train.csv --scraped scraped_urls.csv
```

## Outputs

- `model.pt`: checkpoint containing PyTorch `state_dict`
- `results.csv`: cross-validation hyperparameter comparisons on a held-out split
- `validation_errors.csv`: incorrectly predicted validation headlines, with prediction scores


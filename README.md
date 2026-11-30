## 519Final_p
We extended our original logistic regression model by collecting more
news URLs and experimenting with different word and character n-gram
features and regularization parameters.

## Setup
Put `url_train.csv` in the project folder.
numpy
pandas
scikit-learn
scipy
torch

```bash
pip install -r requirements.txt
```

## Data
We collected additional URLs from Fox News and NBC News.

```bash
python scrape.py --per-source 150 --pause 3 --output scraped_urls.csv
python build_dataset.py
```

Check the websites' scraping policies before collecting data.

We removed duplicate headlines and headlines with conflicting labels.
The original data was split into 80% training and 20% validation.
The newly collected data was only added to the training set so that
we could keep the same validation set for comparison.

The processed data is saved in `hf_dataset/`:

- `train.csv`
- `validation.csv`
- `collection_report.json`

Labels: 0 = Fox News, 1 = NBC News.

## Training
```bash
python -m unittest test_preprocess.py
python train.py --train hf_dataset/train.csv --valid hf_dataset/validation.csv
```

We tested three feature settings and four values of C.
After selecting the best setting based on validation performance,
we retrained the model on all labeled data and saved it as `model.pt`.

## Hugging Face
Upload `hf_dataset/train.csv` and `hf_dataset/validation.csv` to the dataset repository

## For leaderboard
- `model.py`
- `preprocess.py`
- `model.pt`

`eval_project_b.py` for final testing

"""Refit the frozen nonlinear submission configuration without overwriting it.

Outputs are written to --out. This reproduces the selected configuration, not
its historical hyperparameter search. No settings are selected using test labels.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold

from model import Model, transforms, style_features
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from preprocess import extract_headline, get_label

ROOT = Path(__file__).resolve().parent


def load_data(paths):
    frames = []
    for path in paths:
        d = pd.read_csv(path, dtype=str, keep_default_na=False)
        d['headline'] = d.url.map(extract_headline)
        d['label'] = d.url.map(get_label)
        d['origin'] = Path(path).name
        frames.append(d[['url', 'headline', 'label', 'origin']])
    d = pd.concat(frames, ignore_index=True)
    n_raw = len(d)
    d = d[d.label.notna() & d.headline.ne('')].copy()
    n_valid = len(d)
    conflicts = d.groupby('headline').label.nunique()
    d = d[~d.headline.isin(conflicts[conflicts > 1].index)]
    n_conflict = n_valid - len(d)
    d = d.drop_duplicates('headline').reset_index(drop=True)
    d['label'] = d.label.astype(int)
    return d, dict(raw=n_raw, invalid_or_empty=n_raw-n_valid, conflicting_rows=n_conflict,
                   duplicate_rows=n_valid-n_conflict-len(d), clean=len(d),
                   class_counts={str(k): int(v) for k,v in d.label.value_counts().items()})


def fit_view(X, y, idx, C):
    model = LinearSVC(C=C, dual=True, random_state=42, max_iter=4000)
    model.fit(X[idx], y[idx])
    return model.coef_[0], float(model.intercept_[0])


def fit_parts(X, style, y, idx, regularization):
    parts = [fit_view(X[i], y, idx, C) for i,C in enumerate(regularization)]
    scaler = StandardScaler().fit(style[idx])
    m = LogisticRegression(C=1, max_iter=1000).fit(scaler.transform(style[idx]), y[idx])
    c = m.coef_[0]/scaler.scale_
    return parts+[(c, float(m.intercept_[0]-c.dot(scaler.mean_)))]


def scores(parts, X, style, idx):
    return np.column_stack([X[i][idx].dot(c)+b for i,(c,b) in enumerate(parts[:3])] +
                           [style[idx].dot(parts[3][0])+parts[3][1]])


def export_model(parts, hist, config):
    model = Model()
    with torch.no_grad():
        for i, (coef, bias) in enumerate(parts[:3]):
            model.coef[i].copy_(torch.tensor(coef, dtype=torch.float32))
            model.intercept[i] = bias
        model.style_coef.copy_(torch.tensor(parts[3][0], dtype=torch.float32))
        model.intercept[3] = parts[3][1]
        model.blend.copy_(torch.tensor(config['linear_blend'], dtype=torch.float32))
        model.threshold.fill_(config['linear_threshold'])
        fields = {'tree_values': 'value', 'tree_thresholds': 'num_threshold',
                  'tree_features': 'feature_idx', 'tree_left': 'left',
                  'tree_right': 'right', 'tree_leaf': 'is_leaf',
                  'tree_missing_left': 'missing_go_to_left'}
        if len(hist._predictors) != model.tree_values.shape[0]:
            raise ValueError('Tree count does not match submission architecture')
        for i, predictor in enumerate(hist._predictors):
            nodes = predictor[0].nodes
            if len(nodes) > model.tree_values.shape[1]:
                raise ValueError('Tree exceeds submission node capacity')
            for dest, source in fields.items():
                getattr(model, dest)[i, :len(nodes)].copy_(
                    torch.as_tensor(nodes[source].copy()))
        model.tree_base.fill_(float(hist._baseline_prediction[0, 0]))
        model.calibration.copy_(torch.tensor(
            [config['alpha'], config['base_scale'], config['style_scale'],
             config['offset']], dtype=torch.float64))
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--starter', default=str(ROOT / 'data/url_train.csv'))
    parser.add_argument('--extra', nargs='*', default=[str(ROOT / 'data/extra_links.csv')])
    parser.add_argument('--config', default=str(ROOT / 'results/training_config.json'))
    parser.add_argument('--out', default=str(ROOT / 'results/training_run'))
    args = parser.parse_args()
    out = Path(args.out)
    if out.resolve() in {ROOT.resolve(), (ROOT / 'results').resolve()}:
        parser.error('Choose a separate output directory to preserve submitted artifacts.')
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads(Path(args.config).read_text())
    data, stats = load_data([args.starter] + args.extra)
    text = data.headline.tolist()
    y = data.label.to_numpy()
    starter = np.flatnonzero(data.origin.eq(Path(args.starter).name))
    extra = np.flatnonzero(~data.origin.eq(Path(args.starter).name))
    development, test = train_test_split(starter, test_size=.2, random_state=42,
                                          stratify=y[starter])
    original_tr, val = train_test_split(development, test_size=.25, random_state=42,
                                      stratify=y[development])
    original_tr = np.r_[original_tr, extra]
    # Stable ordering reproduces the selected stacked model.
    tr = np.sort(original_tr)
    val_sorted = np.sort(val)
    tree_dev = np.r_[tr, val_sorted]
    linear_dev = tree_dev
    X = [v.transform(text).tocsr() for v in transforms()]
    style = style_features(text)

    def features(parts, indices):
        return np.column_stack([style[indices], scores(parts, X, style, indices)])

    def fit(indices):
        oof = np.zeros((len(indices), 4))
        for train_rows, held_rows in StratifiedKFold(**config['crossfit']).split(indices, y[indices]):
            fold_parts = fit_parts(X, style, y, indices[train_rows], config['linear_Cs'])
            oof[held_rows] = scores(fold_parts, X, style, indices[held_rows])
        inputs = np.column_stack([style[indices], oof])
        return HistGradientBoostingClassifier(**config['tree']).fit(inputs, y[indices])

    train_parts = fit_parts(X, style, y, tr, config['linear_Cs'])
    validation_hist = fit(tr)
    validation_model = export_model(train_parts, validation_hist, config)
    validation_pred = np.array(validation_model.predict([text[i] for i in val_sorted])) == 'NBC'
    hist = fit(tree_dev)
    parts = fit_parts(X, style, y, linear_dev, config['linear_Cs'])
    evaluated = export_model(parts, hist, config)
    holdout = data.iloc[test].copy()
    margins = evaluated.decision_function(holdout.headline.tolist())
    pred = (margins >= 0).astype(int)
    # Check the portable tree implementation against sklearn before saving.
    linear_scores = scores(parts, X, style, test).dot(config['linear_blend']) - config['linear_threshold']
    expected = ((1-config['alpha'])*linear_scores/config['base_scale']
                + config['alpha']*hist._raw_predict(features(parts, test)).ravel()/config['style_scale']
                - config['offset'])
    error = float(np.max(np.abs(margins - expected)))
    # Linear coefficients are exported as float32; trees retain float64.
    if not np.allclose(margins, expected, atol=1e-5, rtol=1e-5):
        raise ValueError('Exported model disagrees with fitted estimators')
    torch.save(evaluated.state_dict(), out / 'evaluated_model.pt')
    all_idx = np.arange(len(data))
    final = export_model(fit_parts(X, style, y, all_idx, config['linear_Cs']),
                         fit(all_idx), config)
    torch.save(final.state_dict(), out / 'model.pt')
    holdout['prediction'] = pred
    holdout['margin'] = margins
    holdout.to_csv(out / 'heldout_predictions.csv', index=False)
    data['split'] = 'train'
    data.loc[val, 'split'] = 'validation'
    data.loc[test, 'split'] = 'test'
    data.to_csv(out / 'dataset.csv', index=False)
    result = dict(dataset=stats, config=config,
                  validation_accuracy=float(accuracy_score(y[val_sorted], validation_pred)),
                  holdout_accuracy=float(accuracy_score(y[test], pred)),
                  correct=int(np.sum(pred == y[test])), holdout_rows=len(test),
                  export_max_score_error=error,
                  confusion_matrix=confusion_matrix(y[test], pred).tolist(),
                  classification_report=classification_report(y[test], pred, output_dict=True),
                  note='Frozen configuration refit; historical holdout was inspected previously. '
                       'Full-data model.pt has no independent holdout score.')
    (out / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ['validation_accuracy', 'holdout_accuracy',
                                          'correct', 'holdout_rows', 'export_max_score_error']}, indent=2))
    print('Artifacts written to', out)


if __name__ == '__main__':
    main()

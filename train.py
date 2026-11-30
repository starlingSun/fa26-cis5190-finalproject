import argparse
import csv

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

from model import CHAR_RANGES, get_model, vectorize
from preprocess import prepare_data


def load_data(path):
    X, y = prepare_data(path)
    if len(y) != len(X):
        raise ValueError(f'missing labels in {path}')
    frame = pd.DataFrame({'headline': X, 'label': y})
    frame = frame[frame['headline'].str.len() > 0]

    # remove ambiguous or duplicate headlines
    conflicts = frame.groupby('headline')['label'].nunique()
    ambiguous = set(conflicts[conflicts > 1].index)
    frame = frame[~frame['headline'].isin(ambiguous)]
    return frame.drop_duplicates('headline').reset_index(drop=True)


def classifier(c):
    return LogisticRegression(
        C=c, solver='liblinear', max_iter=1000, random_state=42
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', default='url_train.csv')
    parser.add_argument('--valid')
    parser.add_argument('--output', default='model.pt')
    parser.add_argument('--results', default='results.csv')
    parser.add_argument('--errors', default='validation_errors.csv')
    args = parser.parse_args()

    train = load_data(args.train)
    if args.valid:
        valid = load_data(args.valid)
        if set(train['headline']) & set(valid['headline']):
            raise ValueError('data leakage: validation headlines in training')
    else:
        train, valid = train_test_split(
            train, test_size=0.2, random_state=42,
            stratify=train['label']
        )

    trials = []
    best = None
    for mode, char_range in enumerate(CHAR_RANGES):
        X_train = vectorize(train['headline'].tolist(), mode)
        X_valid = vectorize(valid['headline'].tolist(), mode)
        for c in (0.1, 1.0, 10.0, 30.0):
            fitted = classifier(c).fit(X_train, train['label'])
            predicted = fitted.predict(X_valid)
            accuracy = accuracy_score(valid['label'], predicted)
            trials.append((mode, char_range, c, accuracy))
            print(f'char={char_range} C={c:g} accuracy={accuracy:.4f}')
            if best is None or accuracy > best['accuracy']:
                best = {'mode': mode, 'c': c, 'accuracy': accuracy,
                        'model': fitted, 'prediction': predicted,
                        'X_valid': X_valid}

    with open(args.results, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['feature_mode', 'char_range', 'C', 'validation_accuracy'])
        writer.writerows(trials)

    # record the mistakes from the best validation model
    errors = valid[['headline', 'label']].copy()
    errors['predicted_label'] = best['prediction']
    errors['decision_score'] = best['model'].decision_function(best['X_valid'])
    errors = errors[errors['label'] != errors['predicted_label']]
    errors.to_csv(args.errors, index=False)

    print('confusion matrix:')
    print(confusion_matrix(valid['label'], best['prediction'], labels=[0, 1]))
    print(f'best validation accuracy: {best["accuracy"]:.4f}')

    # refit once using all labeled examples after model selection
    combined = pd.concat([train, valid], ignore_index=True)
    combined = combined.drop_duplicates('headline')
    X_all = vectorize(combined['headline'].tolist(), best['mode'])
    fitted = classifier(best['c']).fit(X_all, combined['label'])
    model = get_model()
    with torch.no_grad():
        model.feature_mode.fill_(best['mode'])
        model.linear.weight.copy_(
            torch.from_numpy(fitted.coef_.astype(np.float32))
        )
        model.linear.bias.copy_(
            torch.from_numpy(fitted.intercept_.astype(np.float32))
        )
    torch.save(model.state_dict(), args.output)
    print(f'saved {args.output}; trained on {len(combined)} headlines')
    print(f'feature mode={best["mode"]}, C={best["c"]:g}')


if __name__ == '__main__':
    main()

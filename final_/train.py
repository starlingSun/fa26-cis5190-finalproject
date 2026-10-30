import argparse
import csv

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

from model import get_model, vectorize
from preprocess import prepare_data


def load_data(paths):
    frames = []
    for path in paths:
        X, y = prepare_data(path)
        if len(y) != len(X):
            raise ValueError(f'missing source labels in {path}')
        frames.append(pd.DataFrame({'headline': X, 'label': y}))

    data = pd.concat(frames, ignore_index=True)
    data = data[data['headline'].str.len() > 0].copy()

    # remove duplicates and labels that conflict
    conflicts = data.groupby('headline')['label'].nunique()
    ambiguous = set(conflicts[conflicts > 1].index)
    data = data[~data['headline'].isin(ambiguous)]
    data = data.drop_duplicates(subset='headline')

    if data['label'].nunique() != 2:
        raise ValueError('training data must contain both Fox News and NBC News')
    if data['label'].value_counts().min() < 2:
        raise ValueError('each source needs at least two unique headlines')
    return data.reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', default='url_train.csv')
    parser.add_argument('--scraped', default=None)
    parser.add_argument('--output', default='model.pt')
    parser.add_argument('--results', default='results.csv')
    parser.add_argument('--errors', default='validation_errors.csv')
    args = parser.parse_args()

    paths = [args.train]
    if args.scraped:
        paths.append(args.scraped)
    data = load_data(paths)
    train, valid = train_test_split(
        data, test_size=0.2, random_state=42, stratify=data['label']
    )

    X_train = vectorize(train['headline'].tolist())
    X_valid = vectorize(valid['headline'].tolist())
    y_train = train['label'].to_numpy()
    y_valid = valid['label'].to_numpy()

    scores = []
    best_model = None
    best_accuracy = -1.0
    for c in [0.1, 1.0, 10.0]:
        classifier = LogisticRegression(
            C=c, max_iter=1000, solver='liblinear', random_state=42
        )
        classifier.fit(X_train, y_train)
        predicted = classifier.predict(X_valid)
        accuracy = accuracy_score(y_valid, predicted)
        scores.append((c, accuracy))
        print(f'C={c:g} validation accuracy={accuracy:.4f}')
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = classifier
            best_c = c

    with open(args.results, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['C', 'validation_accuracy'])
        writer.writerows(scores)

    # save misclassified headlines for error analysis
    predicted = best_model.predict(X_valid)
    decision_scores = best_model.decision_function(X_valid)
    errors = valid[['headline', 'label']].copy()
    errors['predicted_label'] = predicted
    errors['decision_score'] = decision_scores
    errors = errors[errors['label'] != errors['predicted_label']].copy()
    errors['margin'] = np.abs(errors['decision_score'])
    errors = errors.sort_values('margin', ascending=False)
    errors.to_csv(args.errors, index=False)

    print('validation confusion matrix (rows=true, columns=predicted):')
    print(confusion_matrix(y_valid, predicted, labels=[0, 1]))
    print(f'validation errors: {len(errors)} saved to {args.errors}')

    # refit on the complete labeled dataset
    X_all = vectorize(data['headline'].tolist())
    classifier = LogisticRegression(
        C=best_c, max_iter=1000, solver='liblinear', random_state=42
    )
    classifier.fit(X_all, data['label'].to_numpy())

    model = get_model()
    with torch.no_grad():
        model.linear.weight.copy_(
            torch.from_numpy(classifier.coef_.astype(np.float32))
        )
        model.linear.bias.copy_(
            torch.from_numpy(classifier.intercept_.astype(np.float32))
        )
    torch.save(model.state_dict(), args.output)
    print(f'saved {args.output} using {len(data)} unique headlines')
    print(f'best C={best_c:g}')


if __name__ == '__main__':
    main()

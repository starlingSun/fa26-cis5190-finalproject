import argparse

import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', default='results.csv')
    parser.add_argument('--baseline-accuracy', type=float, required=True)
    parser.add_argument('--output', default='validation_accuracy.png')
    args = parser.parse_args()

    results = pd.read_csv(args.results).sort_values('C')
    plt.figure(figsize=(7, 4))
    plt.plot(results['C'], results['validation_accuracy'], marker='o', label='our model')
    plt.axhline(args.baseline_accuracy, linestyle='--', label='course baseline')
    plt.xscale('log')
    plt.xlabel('regularization parameter C')
    plt.ylabel('validation accuracy')
    plt.title('News Source Classification')
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output, dpi=180)
    plt.close()
    print(f'saved {args.output}')


if __name__ == '__main__':
    main()

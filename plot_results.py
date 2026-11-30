from pathlib import Path
import json
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'

RESULTS.mkdir(parents=True, exist_ok=True)


# Load model evaluation results
m = json.loads((RESULTS / 'metrics.json').read_text())
d = m['results']

labels = [
    'Majority',
    'Local MLP',
    'Word',
    'Char',
    'Char within',
    'Style',
    'Blend'
]


# Plot validation and holdout accuracy
fig, ax = plt.subplots(figsize=(9, 4.5))

ax.plot(
    labels,
    [100 * r['validation'] for r in d],
    marker='o',
    label='Validation'
)

ax.plot(
    labels,
    [100 * r['test'] for r in d],
    marker='s',
    label='Internal holdout'
)

ax.set_ylabel('Accuracy (%)')
ax.set_ylim(45, 90)
ax.set_title('News source classification: model comparison')
ax.legend()
ax.grid(axis='y', alpha=0.25)

fig.tight_layout()
fig.savefig(RESULTS / 'model_comparison.png', dpi=180)
plt.close(fig)


# Analyze classification accuracy by headline length
h = pd.read_csv(RESULTS / 'heldout_predictions.csv')

h['length'] = h.headline.str.split().str.len()
h['correct'] = h.label == h.prediction

h['bin'] = pd.cut(
    h.length,
    [0, 5, 9, 13, float('inf')],
    labels=['1–5', '6–9', '10–13', '14+']
)

length_analysis = (
    h.groupby('bin', observed=True)
    .correct.agg(['count', 'mean'])
    .rename(columns={'mean': 'accuracy'})
)

length_analysis.to_csv(RESULTS / 'length_analysis.csv')


print('Model comparison chart saved to results/model_comparison.png')
print('Length analysis saved to results/length_analysis.csv')
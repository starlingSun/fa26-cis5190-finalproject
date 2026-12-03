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

fig, ax = plt.subplots(figsize=(8, 4.5))
labels = [r['model'] for r in d]
for key, label, marker in [('validation', 'Validation', 'o'),
                           ('test', 'Internal holdout', 's')]:
    values = [100 * r[key] for r in d]
    ax.plot(labels, values, marker=marker, label=label)
ax.set_ylabel('Accuracy (%)')
ax.set_ylim(65, 95)
ax.set_title('Official baseline vs. current model (same data splits)')
ax.grid(axis='y', alpha=.25)
ax.legend()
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
"""Refit the official baseline on our fixed splits for a controlled comparison."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/official_baseline'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    model_module = load('official_model', ROOT / 'official_baseline/model.py')
    prep = load('official_preprocessing', ROOT / 'official_baseline/preprocess.py')
    # The unmodified official training source imports these short module names.
    previous = {name: sys.modules.get(name) for name in ['model', 'preprocess']}
    try:
        sys.modules['model'] = model_module
        sys.modules['preprocess'] = prep
        training = load('official_training', ROOT / 'official_baseline/train_baseline.py')
    finally:
        for name, old in previous.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
    data = pd.read_csv(ROOT / 'data/dataset.csv')
    texts, labels = prep.prepare_data(str(ROOT / 'data/dataset.csv'))
    assert len(texts) == len(data)
    target, mapping = training.encode_labels(labels)
    assert mapping == {'FoxNews': 0, 'NBC': 1}
    assert np.array_equal(target.numpy(), data.label.to_numpy())
    tr = np.flatnonzero(data.split.eq('train'))
    val = np.flatnonzero(data.split.eq('validation'))
    test = np.flatnonzero(data.split.eq('test'))
    dev = np.r_[tr, val]

    def fit(indices):
        training.set_seed(42)
        model = model_module.NewsClassifier()
        training.train(model, [texts[i] for i in indices], target[indices],
                       [texts[i] for i in val], target[val],
                       device='cpu', epochs=5, batch_size=64, lr=.001, weight_decay=0.)
        # The official train function uses validation only for logging, not selection.
        model.eval()
        return model

    print('Official baseline: training split -> validation', flush=True)
    model = fit(tr)
    predictions = model.predict([texts[i] for i in val])
    validation = float(np.mean(np.asarray(predictions) == target[val].numpy()))
    print('Official baseline: train + validation -> holdout; epoch validation logs now include training rows.', flush=True)
    model = fit(dev)
    torch.save(model.state_dict(), OUT / 'evaluated_model.pt')
    evaluator = load('official_evaluator', ROOT / 'eval_project_b.py')
    truth, hidden_path = evaluator._hide_answers(str(ROOT / 'results/heldout_predictions.csv'))
    try:
        official_inputs, _ = prep.prepare_data(hidden_path)
        pred, seconds, ms = evaluator._predict_in_batches(model, official_inputs)
        baseline_accuracy = evaluator.accuracy_robust(pred, truth)
        current_model_module = load('current_model', ROOT / 'model.py')
        current_prep = load('current_preprocessing', ROOT / 'preprocess.py')
        current = current_model_module.get_model()
        current.load_state_dict(torch.load(ROOT / 'results/evaluated_model.pt',
                                          weights_only=True, map_location='cpu'))
        current.eval()
        inputs, _ = current_prep.prepare_data(hidden_path)
        current_pred, current_seconds, current_ms = evaluator._predict_in_batches(current, inputs)
        current_accuracy = evaluator.accuracy_robust(current_pred, truth)
    finally:
        Path(hidden_path).unlink(missing_ok=True)
    result = dict(source_folder='https://drive.google.com/drive/folders/1CrpTTqGcI4T7lcrDCsgp_vbw4LAKmNJB',
                  protocol='Official architecture, preprocessing, optimizer, and five-epoch defaults; '
                           'refit on identical project splits. No early stopping or test-based tuning.',
                  provided_checkpoint_used=False,
                  split=dict(train=len(tr), validation=len(val), test=len(test)),
                  label_mapping=mapping,
                  official_baseline=dict(validation_accuracy=validation,
                                         holdout_accuracy=baseline_accuracy,
                                         total_infer_seconds=seconds, avg_infer_ms=ms),
                  current_model=dict(holdout_accuracy=current_accuracy,
                                     total_infer_seconds=current_seconds, avg_infer_ms=current_ms),
                  caveat='Internal comparison, not the official hidden-test baseline score. '
                         'The current model was developed using this reused historical holdout.',
                  official_source_hashes={name:hashlib.sha256((ROOT/'official_baseline'/name).read_bytes()).hexdigest()
                                          for name in ['model.py','preprocess.py','train_baseline.py']})
    (OUT/'comparison.json').write_text(json.dumps(result, indent=2)+'\n')
    # _hide_answers consumes the saved holdout order; retain that order here too.
    held = pd.read_csv(ROOT/'results/heldout_predictions.csv')
    held['official_baseline_prediction'] = pred
    held.to_csv(OUT/'heldout_predictions.csv', index=False)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()

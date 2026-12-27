"""Experiment 4: Tune the probability cutoff for the image-only classifier.

Run: python Experiment4_ThresholdTuning.py
Requires: outputs/updated_DataSplit_60_20_20.npz
Only training and validation arrays are loaded. Test data remains untouched.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, log_loss, confusion_matrix)

OUTPUT_DIR = Path('outputs')
SPLIT_FILE = OUTPUT_DIR / 'updated_DataSplit_60_20_20.npz'
C_VALUE = 0.001
CLASS_WEIGHT = 'balanced'
BASELINE_THRESHOLD = 0.50
MIN_RECALL = 0.70  # Our chosen goal: do not go below Experiment 1's validation recall.
RANDOM_STATE = 42

if not SPLIT_FILE.exists():
    raise FileNotFoundError(f'Missing {SPLIT_FILE}. Run updated_DataSplit.py first.')

# The split file was created by our own script; do not enable pickle for untrusted files.
with np.load(SPLIT_FILE, allow_pickle=True) as data:
    X_train = data['X_train']
    y_train = data['y_train'].astype(int)
    X_val = data['X_val']
    y_val = data['y_val'].astype(int)
    train_groups = data['train_groups'].astype(str)
    val_groups = data['val_groups'].astype(str)
    val_names = data['val_names'].astype(str)

if not set(train_groups).isdisjoint(set(val_groups)):
    raise ValueError('Training and validation groups overlap.')
if X_train.shape[1] != X_val.shape[1]:
    raise ValueError('Training and validation features have different dimensions.')
if not np.isfinite(X_train).all() or not np.isfinite(X_val).all():
    raise ValueError('Features contain NaN or infinity.')
if set(np.unique(y_train)) != {0, 1} or set(np.unique(y_val)) != {0, 1}:
    raise ValueError('Both classes must be present in each set.')

# Train ONCE. The only thing we change in this experiment is the cutoff.
model = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(
        C=C_VALUE, class_weight=CLASS_WEIGHT, solver='liblinear',
        max_iter=3000, random_state=RANDOM_STATE,
    )),
])
model.fit(X_train, y_train)
train_prob = model.predict_proba(X_train)[:, 1]
val_prob = model.predict_proba(X_val)[:, 1]

# Thresholds include the original 0.50 and a wider range on both sides.
thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)


def evaluate(labels, probabilities, threshold):
    predicted = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        'accuracy': float(accuracy_score(labels, predicted)),
        'precision': float(precision_score(labels, predicted, zero_division=0)),
        'recall': float(recall_score(labels, predicted, zero_division=0)),
        'f1': float(f1_score(labels, predicted, zero_division=0)),
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
    }


print('EXPERIMENT 4: PREDICTION THRESHOLD TUNING')
print(f'Training images: {len(y_train)} | Validation images: {len(y_val)}')
print(f'Fixed model: C={C_VALUE}, class_weight={CLASS_WEIGHT}')
print('Training the classifier once; only the probability threshold changes.')
print('No test images are loaded or evaluated.\n')

rows = []
for threshold in thresholds:
    train_metrics = evaluate(y_train, train_prob, float(threshold))
    val_metrics = evaluate(y_val, val_prob, float(threshold))
    rows.append({
        'threshold': float(threshold),
        **{f'train_{k}': v for k, v in train_metrics.items()},
        **{f'val_{k}': v for k, v in val_metrics.items()},
    })
    print(f'Threshold={threshold:.2f} | validation precision={val_metrics["precision"]:.4f}, '
          f'recall={val_metrics["recall"]:.4f}, F1={val_metrics["f1"]:.4f} | '
          f'FP={val_metrics["fp"]}, FN={val_metrics["fn"]}')

results = pd.DataFrame(rows)
baseline = results.loc[np.isclose(results['threshold'], BASELINE_THRESHOLD)].iloc[0]

# Select based on validation only. A minimum recall of 70% is a research choice,
# not a clinical safety threshold. Ties: prefer fewer false positives, then 0.50 proximity.
eligible = results[results['val_recall'] >= MIN_RECALL - 1e-10].copy()
if eligible.empty:
    raise RuntimeError('No threshold met the minimum validation recall requirement.')
eligible['distance_to_baseline'] = (eligible['threshold'] - BASELINE_THRESHOLD).abs()
selected = eligible.sort_values(
    ['val_f1', 'val_fp', 'distance_to_baseline'], ascending=[False, True, True]
).iloc[0]

print('\nROC-AUC does not change with threshold:')
print(f'  Training ROC-AUC:   {roc_auc_score(y_train, train_prob):.4f}')
print(f'  Validation ROC-AUC: {roc_auc_score(y_val, val_prob):.4f}')
print('Log loss also stays the same because the predicted probabilities do not change:')
print(f'  Training log loss:   {log_loss(y_train, train_prob):.4f}')
print(f'  Validation log loss: {log_loss(y_val, val_prob):.4f}')
print('\nBASELINE (threshold=0.50):')
print(f'  Precision={baseline["val_precision"]:.4f}, Recall={baseline["val_recall"]:.4f}, '
      f'F1={baseline["val_f1"]:.4f}, FP={int(baseline["val_fp"])}, FN={int(baseline["val_fn"])}')
print(f'\nEXPLORATORY CHOICE (best validation F1 with recall >= {MIN_RECALL:.0%}):')
print(f'  Threshold={selected["threshold"]:.2f}, Precision={selected["val_precision"]:.4f}, '
      f'Recall={selected["val_recall"]:.4f}, F1={selected["val_f1"]:.4f}, '
      f'FP={int(selected["val_fp"])}, FN={int(selected["val_fn"])}')
print('  This choice was made on validation data; it is not a final test result.')

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
comparison_file = OUTPUT_DIR / 'Experiment4_threshold_comparison.csv'
results.to_csv(comparison_file, index=False)

predictions_file = OUTPUT_DIR / 'Experiment4_validation_probabilities.csv'
pd.DataFrame({
    'image_name': val_names,
    'actual_T2D': y_val,
    'predicted_probability': val_prob,
    'baseline_prediction': (val_prob >= BASELINE_THRESHOLD).astype(int),
    'selected_prediction': (val_prob >= float(selected['threshold'])).astype(int),
}).to_csv(predictions_file, index=False)

summary = {
    'experiment': 'Experiment 4 - Prediction threshold tuning',
    'model': {'C': C_VALUE, 'class_weight': CLASS_WEIGHT, 'solver': 'liblinear'},
    'training_images': len(y_train), 'validation_images': len(y_val),
    'baseline_threshold': BASELINE_THRESHOLD,
    'minimum_validation_recall': MIN_RECALL,
    'chosen_threshold_exploratory': float(selected['threshold']),
    'baseline_validation': {k.removeprefix('val_'): float(v) for k, v in baseline.items() if k.startswith('val_')},
    'chosen_validation': {k.removeprefix('val_'): float(v) for k, v in selected.items() if k.startswith('val_')},
    'train_roc_auc': float(roc_auc_score(y_train, train_prob)),
    'validation_roc_auc': float(roc_auc_score(y_val, val_prob)),
    'train_log_loss': float(log_loss(y_train, train_prob)),
    'validation_log_loss': float(log_loss(y_val, val_prob)),
    'test_set_used': False,
    'note': 'Exploratory validation-based selection; confirm once on held-out test only after all experiments.',
}
summary_file = OUTPUT_DIR / 'Experiment4_threshold_results.json'
summary_file.write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(f'\nSaved threshold comparison: {comparison_file}')
print(f'Saved validation probabilities: {predictions_file}')
print(f'Saved summary: {summary_file}')

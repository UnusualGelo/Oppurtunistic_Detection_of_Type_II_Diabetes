"""Experiment 3: Class weights for image-only diabetes classification.

Run from your project folder after updated_DataSplit.py:
    python Experiment3_ClassWeights.py

Uses only training and validation embeddings. The final test set is not loaded.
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
THRESHOLD = 0.50
RANDOM_STATE = 42

if not SPLIT_FILE.exists():
    raise FileNotFoundError(f'Missing {SPLIT_FILE}. Run updated_DataSplit.py first.')

# Only load the training and validation arrays, not the test set.
# allow_pickle is used because our own split file contains object-valued group arrays.
# Do not use allow_pickle=True with files from untrusted sources.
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
    raise ValueError('Feature counts do not match.')
if not np.isfinite(X_train).all() or not np.isfinite(X_val).all():
    raise ValueError('Features contain NaN or infinity.')
if set(np.unique(y_train)) != {0, 1} or set(np.unique(y_val)) != {0, 1}:
    raise ValueError('Both classes must be present in training and validation.')

# Compare equal weights, automatic balancing, and custom diabetes weights.
# For custom weights, class 0 always has weight 1; class 1 changes.
settings = [
    ('None_equal', None),
    ('Balanced_auto', 'balanced'),
    ('Diabetes_0.5', {0: 1.0, 1: 0.5}),
    ('Diabetes_0.75', {0: 1.0, 1: 0.75}),
    ('Diabetes_1.5', {0: 1.0, 1: 1.5}),
    ('Diabetes_2.0', {0: 1.0, 1: 2.0}),
    ('Diabetes_2.5', {0: 1.0, 1: 2.5}),
    ('Diabetes_3.0', {0: 1.0, 1: 3.0}),
]


def calculate_metrics(labels, probabilities):
    predictions = (probabilities >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        'accuracy': float(accuracy_score(labels, predictions)),
        'precision': float(precision_score(labels, predictions, zero_division=0)),
        'recall': float(recall_score(labels, predictions, zero_division=0)),
        'f1': float(f1_score(labels, predictions, zero_division=0)),
        'roc_auc': float(roc_auc_score(labels, probabilities)),
        'log_loss': float(log_loss(labels, probabilities, labels=[0, 1])),
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
    }


print('EXPERIMENT 3: CLASS WEIGHTS')
print(f'Training: {len(y_train)} | Validation: {len(y_val)}')
print(f'Fixed C = {C_VALUE}, threshold = {THRESHOLD}')
print('Only image embeddings are used; no test data is loaded.\n')

results = []
for name, weights in settings:
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(
            C=C_VALUE,
            class_weight=weights,
            solver='liblinear',
            max_iter=3000,
            random_state=RANDOM_STATE,
        )),
    ])
    model.fit(X_train, y_train)
    train_prob = model.predict_proba(X_train)[:, 1]
    val_prob = model.predict_proba(X_val)[:, 1]
    train_metrics = calculate_metrics(y_train, train_prob)
    val_metrics = calculate_metrics(y_val, val_prob)

    results.append({
        'setting': name,
        'class_weight': str(weights),
        'C': C_VALUE,
        'threshold': THRESHOLD,
        **{f'train_{key}': value for key, value in train_metrics.items()},
        **{f'val_{key}': value for key, value in val_metrics.items()},
    })

    # Keep validation predictions for later analysis, without using test data.
    pd.DataFrame({
        'image_name': val_names,
        'actual_T2D': y_val,
        'predicted_probability': val_prob,
        'predicted_T2D': (val_prob >= THRESHOLD).astype(int),
    }).to_csv(OUTPUT_DIR / f'Experiment3_{name}_validation_predictions.csv', index=False)

    print(f'{name} | weights={weights}')
    print(f'  TRAIN: ROC-AUC={train_metrics["roc_auc"]:.4f}, log loss={train_metrics["log_loss"]:.4f}')
    print(f'  VALIDATION: accuracy={val_metrics["accuracy"]:.4f}, precision={val_metrics["precision"]:.4f}, '
          f'recall={val_metrics["recall"]:.4f}, F1={val_metrics["f1"]:.4f}, '
          f'ROC-AUC={val_metrics["roc_auc"]:.4f}, log loss={val_metrics["log_loss"]:.4f}')
    print(f'  VALIDATION: TN={val_metrics["tn"]}, FP={val_metrics["fp"]}, '
          f'FN={val_metrics["fn"]}, TP={val_metrics["tp"]}\n')

comparison = pd.DataFrame(results)
comparison_path = OUTPUT_DIR / 'Experiment3_class_weights_comparison.csv'
comparison.to_csv(comparison_path, index=False)

json_path = OUTPUT_DIR / 'Experiment3_class_weights_results.json'
with open(json_path, 'w', encoding='utf-8') as file:
    json.dump({'experiment': 'Class weights', 'train_images': len(y_train),
               'validation_images': len(y_val), 'C': C_VALUE,
               'threshold': THRESHOLD, 'results': results}, file, indent=2)

# Display the best validation AUC without treating it as a final test result.
best = comparison.loc[comparison['val_roc_auc'].idxmax()]
print('Highest validation ROC-AUC:', best['setting'], f'({best["val_roc_auc"]:.4f})')
print('Saved comparison:', comparison_path)
print('Saved detailed results:', json_path)
print('Next: Review recall, false positives, and ROC-AUC together before selecting settings.')

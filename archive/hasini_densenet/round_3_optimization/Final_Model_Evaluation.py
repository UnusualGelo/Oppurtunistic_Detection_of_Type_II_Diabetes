"""AI Health4ALL: locked final image-only model and baseline comparison.

First run: python Final_Model_Evaluation.py
Review grouping audit. Only after confirming that groups reflect patients:
    python Final_Model_Evaluation.py --run-final-test --confirm-grouping-reviewed

If grouping cannot be verified, report the split as image-level, not patient-level.
The final test should be run ONCE, without adjusting the model afterward.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, log_loss, confusion_matrix)

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / 'outputs' / 'updated_DataSplit_60_20_20.npz'
OUT = ROOT / 'outputs'

parser = argparse.ArgumentParser(description='Locked final model evaluation; preflight by default.')
parser.add_argument('--run-final-test', action='store_true', help='Run the one-time held-out test evaluation')
parser.add_argument('--confirm-grouping-reviewed', action='store_true', help='Acknowledge review of grouping limitations')
args = parser.parse_args()

if not SPLIT.exists():
    raise FileNotFoundError(f'Missing {SPLIT}. Run updated_DataSplit.py in this project first.')

# This is our own trusted NPZ file; allow_pickle supports the original object-type group arrays.
with np.load(SPLIT, allow_pickle=True) as data:
    X_train, X_val = data['X_train'], data['X_val']
    y_train, y_val = data['y_train'].astype(int), data['y_val'].astype(int)
    train_groups = data['train_groups'].astype(str)
    val_groups = data['val_groups'].astype(str)
    train_names = data['train_names'].astype(str)
    val_names = data['val_names'].astype(str)
    # Do not load X_test, y_test, or test_names during preflight.
    test_groups = data['test_groups'].astype(str)
    n_test = len(test_groups)

if X_train.shape[1] != 1024 or X_val.shape[1] != 1024:
    raise ValueError('Expected 1,024 DenseNet features. Review the input dataset.')
if not (set(train_groups).isdisjoint(val_groups)
        and set(train_groups).isdisjoint(test_groups)
        and set(val_groups).isdisjoint(test_groups)):
    raise ValueError('Group overlap detected. Do not evaluate.')
if not (len(X_train) == len(y_train) == len(train_names) == len(train_groups)
        and len(X_val) == len(y_val) == len(val_names) == len(val_groups)):
    raise ValueError('Array lengths do not match.')

all_groups = np.concatenate([train_groups, val_groups, test_groups])
unique_groups = len(set(all_groups))
print('FINAL MODEL — PRE-FLIGHT AUDIT')
print(f'Train: {len(y_train)} | Validation: {len(y_val)} | Held-out test: {n_test}')
print(f'Grouping keys: {unique_groups} distinct keys across {len(all_groups)} images')
print('Group overlap across splits: NONE')
if unique_groups == len(all_groups):
    print('WARNING: Every image has a unique group key. This split provides NO evidence of')
    print('patient-level separation. The filename-prefix rule may be image-level only.')
else:
    print('Some group keys repeat, but this does NOT establish that they are patient IDs.')
print('Please verify grouping against a real patient identifier or dataset documentation.')
print('No clinical metadata is used as a model predictor.')

if not args.run_final_test:
    print('\nPreflight complete. No test labels or features were accessed.')
    print('After reviewing the grouping limitation, run:')
    print('  python Final_Model_Evaluation.py --run-final-test --confirm-grouping-reviewed')
    raise SystemExit(0)
if not args.confirm_grouping_reviewed:
    parser.error('--run-final-test requires --confirm-grouping-reviewed')

# The architecture and parameters are locked BEFORE the held-out test is read.
def make_model(use_pca):
    steps = [('scaler', StandardScaler())]
    if use_pca:
        steps.append(('pca', PCA(n_components=50, svd_solver='randomized', random_state=42)))
    steps.append(('classifier', LogisticRegression(C=0.001, class_weight='balanced',
                                                  solver='liblinear', max_iter=2000,
                                                  random_state=42)))
    return Pipeline(steps)

models = {'No_PCA_baseline': make_model(False), 'PCA_50_final': make_model(True)}
for model in models.values():
    model.fit(X_train, y_train)

# Unlock held-out test only after all model choices have been fixed and fitted.
with np.load(SPLIT, allow_pickle=True) as data:
    X_test = data['X_test']
    y_test = data['y_test'].astype(int)
    test_names = data['test_names'].astype(str)
if not (len(X_test) == len(y_test) == len(test_names) == n_test):
    raise ValueError('Test array lengths do not match.')
if len(set(test_names).intersection(set(train_names) | set(val_names))) > 0:
    raise ValueError('Image names overlap between splits.')

rows = []
preds = pd.DataFrame({'image_name': test_names, 'actual_T2D': y_test})
for label, model in models.items():
    probabilities = model.predict_proba(X_test)[:, 1]
    predicted = (probabilities >= 0.50).astype(int)
    tn, fp, fn, tp = [int(x) for x in confusion_matrix(y_test, predicted, labels=[0, 1]).ravel()]
    result = dict(model=label, accuracy=float(accuracy_score(y_test, predicted)),
                  precision=float(precision_score(y_test, predicted, zero_division=0)),
                  recall=float(recall_score(y_test, predicted, zero_division=0)),
                  f1=float(f1_score(y_test, predicted, zero_division=0)),
                  roc_auc=float(roc_auc_score(y_test, probabilities)),
                  log_loss=float(log_loss(y_test, probabilities, labels=[0, 1])),
                  tn=tn, fp=fp, fn=fn, tp=tp)
    rows.append(result)
    preds[f'{label}_probability'] = probabilities
    preds[f'{label}_prediction'] = predicted
    print(f'\n{label}')
    print(f"  Accuracy={result['accuracy']:.4f}, Precision={result['precision']:.4f}, "
          f"Recall={result['recall']:.4f}, F1={result['f1']:.4f}")
    print(f"  ROC-AUC={result['roc_auc']:.4f}, Log loss={result['log_loss']:.4f}")
    print(f'  TN={tn}, FP={fp}, FN={fn}, TP={tp}')

OUT.mkdir(parents=True, exist_ok=True)
comparison = OUT / 'Final_Model_Test_Comparison.csv'
predictions = OUT / 'Final_Model_Test_Predictions.csv'
summary = OUT / 'Final_Model_Test_Results.json'
pd.DataFrame(rows).to_csv(comparison, index=False)
preds.to_csv(predictions, index=False)
summary.write_text(json.dumps({
    'final_model': 'PCA_50_final', 'threshold': 0.50,
    'training_only': True, 'trained_on_validation': False,
    'test_images': len(y_test), 'grouping_verified_as_patient_ids': False,
    'grouping_note': 'Filename-prefix grouping; user must verify true patient identifiers independently.',
    'test_evaluated_once': True, 'results': rows
}, indent=2), encoding='utf-8')
print('\nSaved:', comparison, predictions, summary, sep='\n  ')
print('IMPORTANT: Do not tune model parameters or thresholds using these test results.')
print('These results cannot be called patient-level performance without verified patient IDs.')

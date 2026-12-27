"""Experiment 2: GridSearchCV vs RandomizedSearchCV for image-only T2D prediction.

Run after updated_DataSplit.py from the project root:
    python Experiment2_SearchComparison.py

Uses ONLY saved training/validation embeddings and labels; never reads test arrays.
Note: Group IDs are derived by the split script; verify they represent patients/studies.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, log_loss, confusion_matrix,
)

RANDOM_STATE = 42
THRESHOLD = 0.50  # Keep fixed: threshold tuning is a later experiment.
OUTPUT_DIR = Path('outputs')
SPLIT_FILE = OUTPUT_DIR / 'updated_DataSplit_60_20_20.npz'

if not SPLIT_FILE.exists():
    raise FileNotFoundError(f'Missing {SPLIT_FILE}. Run updated_DataSplit.py first.')

# This NPZ is created locally by our own splitting script. Object-valued group
# arrays require allow_pickle=True; never use this with untrusted NPZ files.
with np.load(SPLIT_FILE, allow_pickle=True) as data:
    X_train = data['X_train']
    y_train = data['y_train'].astype(int)
    train_groups = data['train_groups'].astype(str)
    X_val = data['X_val']
    y_val = data['y_val'].astype(int)
    val_groups = data['val_groups'].astype(str)

if not set(train_groups).isdisjoint(set(val_groups)):
    raise ValueError('Training and validation groups overlap!')
if X_train.shape[1] != X_val.shape[1]:
    raise ValueError('Training and validation feature counts do not match.')
if not np.isfinite(X_train).all() or not np.isfinite(X_val).all():
    raise ValueError('Found NaN or infinite image features.')
if set(np.unique(y_train)) != {0, 1} or set(np.unique(y_val)) != {0, 1}:
    raise ValueError('Both datasets must contain T2D=0 and T2D=1.')

print('EXPERIMENT 2: GRID SEARCH VS RANDOMIZED SEARCH')
print(f'Training: {len(y_train)} images | Validation: {len(y_val)} images')
print('No test images are loaded or evaluated.')
print('Using only DenseNet image embeddings as model inputs.')

# A pipeline prevents scaling information from leaking into CV validation groups.
def make_pipeline():
    return Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(
            solver='liblinear', max_iter=3000, random_state=RANDOM_STATE,
        )),
    ])

# All cross-validation splits are made WITHIN the training set.
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# Grid search: test all 5 x 2 = 10 combinations (50 CV fits).
grid_params = {
    'classifier__C': [0.0001, 0.001, 0.01, 0.1, 1.0],
    'classifier__class_weight': [None, 'balanced'],
}
grid_search = GridSearchCV(
    estimator=make_pipeline(), param_grid=grid_params,
    scoring='roc_auc', cv=cv, n_jobs=-1, refit=True,
    return_train_score=True, error_score='raise',
)

# Randomized search: sample 10 combinations (50 CV fits) from a wider C range.
# Both searches get the SAME number of candidate evaluations.
random_params = {
    'classifier__C': loguniform(1e-5, 10),
    'classifier__class_weight': [None, 'balanced'],
}
random_search = RandomizedSearchCV(
    estimator=make_pipeline(), param_distributions=random_params,
    n_iter=10, scoring='roc_auc', cv=cv, n_jobs=-1,
    random_state=RANDOM_STATE, refit=True,
    return_train_score=True, error_score='raise',
)


def metrics(y_true, probability):
    predicted = (probability >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        'accuracy': float(accuracy_score(y_true, predicted)),
        'precision': float(precision_score(y_true, predicted, zero_division=0)),
        'recall': float(recall_score(y_true, predicted, zero_division=0)),
        'f1': float(f1_score(y_true, predicted, zero_division=0)),
        'roc_auc': float(roc_auc_score(y_true, probability)),
        'log_loss': float(log_loss(y_true, probability, labels=[0, 1])),
        'true_negative': int(tn), 'false_positive': int(fp),
        'false_negative': int(fn), 'true_positive': int(tp),
    }


# Experiment 1 baseline: same initial settings, same split, same threshold.
models = {
    'Experiment1_baseline': make_pipeline().set_params(
        classifier__C=0.001, classifier__class_weight='balanced'
    ),
}
models['Experiment1_baseline'].fit(X_train, y_train)

searches = {'GridSearchCV': grid_search, 'RandomizedSearchCV': random_search}
for name, search in searches.items():
    print(f'\nRunning {name}...')
    search.fit(X_train, y_train, groups=train_groups)
    print('  Best training-CV ROC-AUC:', round(search.best_score_, 4))
    print('  Best settings:', search.best_params_)
    models[name] = search.best_estimator_

rows = []
results = {
    'experiment': 'Experiment 2: Search-method comparison',
    'data': '60/20/20 split; training and validation only; image embeddings',
    'selection_metric': '5-fold group-aware training cross-validation ROC-AUC',
    'validation_threshold': THRESHOLD,
    'test_set_evaluated': False,
    'note': 'Filename-prefix groups must be verified as patient/study IDs.',
    'models': {},
}

for name, model in models.items():
    train_probability = model.predict_proba(X_train)[:, 1]
    val_probability = model.predict_proba(X_val)[:, 1]
    train_metrics = metrics(y_train, train_probability)
    val_metrics = metrics(y_val, val_probability)
    params = model.named_steps['classifier'].get_params()
    selected = {'C': float(params['C']), 'class_weight': params['class_weight']}
    results['models'][name] = {
        'settings': selected, 'training': train_metrics, 'validation': val_metrics,
    }
    if name in searches:
        results['models'][name]['best_training_cv_roc_auc'] = float(searches[name].best_score_)

    rows.append({'method': name, **selected,
                 **{f'train_{k}': v for k, v in train_metrics.items()},
                 **{f'val_{k}': v for k, v in val_metrics.items()}})
    print(f'\n{name} | C={selected["C"]:.6g}, class_weight={selected["class_weight"]}')
    print('  TRAIN: ROC-AUC={:.4f}, log loss={:.4f}'.format(
        train_metrics['roc_auc'], train_metrics['log_loss']))
    print('  VALIDATION: accuracy={:.4f}, precision={:.4f}, recall={:.4f}, F1={:.4f}, ROC-AUC={:.4f}, log loss={:.4f}'.format(
        val_metrics['accuracy'], val_metrics['precision'], val_metrics['recall'],
        val_metrics['f1'], val_metrics['roc_auc'], val_metrics['log_loss']))
    print('  VALIDATION: TN={true_negative}, FP={false_positive}, FN={false_negative}, TP={true_positive}'.format(**val_metrics))

    pd.DataFrame({
        'actual_T2D': y_val,
        'predicted_T2D': (val_probability >= THRESHOLD).astype(int),
        'probability_T2D': val_probability,
    }).to_csv(OUTPUT_DIR / f'Experiment2_{name}_validation_predictions.csv', index=False)

for name, search in searches.items():
    pd.DataFrame(search.cv_results_).to_csv(
        OUTPUT_DIR / f'Experiment2_{name}_search_details.csv', index=False
    )

comparison_file = OUTPUT_DIR / 'Experiment2_comparison.csv'
json_file = OUTPUT_DIR / 'Experiment2_results.json'
pd.DataFrame(rows).to_csv(comparison_file, index=False)
json_file.write_text(json.dumps(results, indent=2), encoding='utf-8')
print('\nSaved comparison:', comparison_file)
print('Saved full results:', json_file)
print('Saved search details and validation predictions in outputs/.')
print('Next: Compare results; do NOT use the test set for model selection.')

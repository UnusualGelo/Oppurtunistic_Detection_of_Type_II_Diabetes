"""Experiment 1: Train and validate an image-only logistic regression classifier.

Requires outputs/updated_DataSplit_60_20_20.npz from updated_DataSplit.py.
Does not access or evaluate the held-out test images.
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

# Step 1: Locate the saved 60/20/20 split.
folder = Path('outputs')
split_file = folder / 'updated_DataSplit_60_20_20.npz'
if not split_file.exists():
    raise FileNotFoundError(f'Missing {split_file}. Run updated_DataSplit.py first.')

# Step 2: Load ONLY training and validation data. Keep testing untouched.
with np.load(split_file, allow_pickle=True) as data:
    X_train = data['X_train']
    y_train = data['y_train'].astype(int)
    X_val = data['X_val']
    y_val = data['y_val'].astype(int)
    train_groups = data['train_groups'].astype(str)
    val_groups = data['val_groups'].astype(str)

if not set(train_groups).isdisjoint(set(val_groups)):
    raise ValueError('Training and validation groups overlap!')
if X_train.shape[1] != X_val.shape[1]:
    raise ValueError('Training and validation feature counts do not match.')

print('EXPERIMENT 1: IMAGE-ONLY MODEL WITH 60/20/20 SPLIT')
print('Training images:', len(y_train))
print('Validation images:', len(y_val))
print('Test images are NOT used in this script.')

# Step 3: Train logistic regression on the existing DenseNet image embeddings.
# This is an initial baseline setting, NOT a reproduction of the tuned Round 2 E4.
# StandardScaler is fitted only on training data through the pipeline.
model = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(
        C=0.001,
        class_weight='balanced',
        solver='liblinear',
        max_iter=2000,
        random_state=42
    ))
])
model.fit(X_train, y_train)

# Step 4: Calculate probabilities and predictions for both datasets.
threshold = 0.50  # Fixed baseline threshold; tune later using validation only.
train_prob = model.predict_proba(X_train)[:, 1]
val_prob = model.predict_proba(X_val)[:, 1]
train_pred = (train_prob >= threshold).astype(int)
val_pred = (val_prob >= threshold).astype(int)

# Step 5: Measure performance. Log loss is NOT epoch-by-epoch CNN training loss.
def get_metrics(actual, predicted, probability):
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        'accuracy': float(accuracy_score(actual, predicted)),
        'precision': float(precision_score(actual, predicted, zero_division=0)),
        'recall': float(recall_score(actual, predicted, zero_division=0)),
        'f1': float(f1_score(actual, predicted, zero_division=0)),
        'roc_auc': float(roc_auc_score(actual, probability)),
        'log_loss': float(log_loss(actual, probability, labels=[0, 1])),
        'true_negative': int(tn),
        'false_positive': int(fp),
        'false_negative': int(fn),
        'true_positive': int(tp)
    }

train_metrics = get_metrics(y_train, train_pred, train_prob)
val_metrics = get_metrics(y_val, val_pred, val_prob)

for name, metrics in [('TRAINING', train_metrics), ('VALIDATION', val_metrics)]:
    print(f'\n{name} RESULTS')
    for key, value in metrics.items():
        print(f'  {key}: {value:.4f}' if isinstance(value, float) else f'  {key}: {value}')

# Step 6: Save metrics and validation predictions for documentation.
folder.mkdir(parents=True, exist_ok=True)
result_file = folder / 'Experiment1_ModelEvaluation_results.json'
result_file.write_text(json.dumps({
    'description': 'Initial image-only logistic regression baseline on new split',
    'C': 0.001, 'class_weight': 'balanced', 'threshold': threshold,
    'train_images': int(len(y_train)), 'validation_images': int(len(y_val)),
    'training': train_metrics, 'validation': val_metrics,
    'test_set_evaluated': False
}, indent=2), encoding='utf-8')

prediction_file = folder / 'Experiment1_validation_predictions.csv'
pd.DataFrame({
    'actual_T2D': y_val,
    'predicted_T2D': val_pred,
    'probability_T2D': val_prob
}).to_csv(prediction_file, index=False)

print('\nSaved results:', result_file)
print('Saved validation predictions:', prediction_file)
print('Next: Review validation metrics before choosing improvements.')

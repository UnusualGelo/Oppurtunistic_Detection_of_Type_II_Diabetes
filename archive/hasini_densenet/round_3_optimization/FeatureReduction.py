"""Experiment 5: Image-only feature reduction with PCA.

Run from your project root after updated_DataSplit.py:
    python Experiment5_PCA_FeatureReduction.py

Only training and validation arrays are loaded; test data is not accessed.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, log_loss, confusion_matrix
)

OUTPUT = Path("outputs")
SPLIT_FILE = OUTPUT / "updated_DataSplit_60_20_20.npz"
if not SPLIT_FILE.exists():
    raise FileNotFoundError(f"Cannot find {SPLIT_FILE}. Run updated_DataSplit.py first.")

# Load only the training and validation arrays, not X_test or y_test.
# allow_pickle=True is needed for object-string group arrays saved in our own file.
# Only use this option with a dataset you created and trust.
with np.load(SPLIT_FILE, allow_pickle=True) as data:
    X_train = data["X_train"]
    y_train = data["y_train"].astype(int)
    X_val = data["X_val"]
    y_val = data["y_val"].astype(int)
    train_groups = data["train_groups"].astype(str)
    val_groups = data["val_groups"].astype(str)

if not set(train_groups).isdisjoint(set(val_groups)):
    raise ValueError("Training and validation groups overlap.")
if X_train.shape[1] != X_val.shape[1]:
    raise ValueError("Training and validation features have different dimensions.")
if len(np.unique(y_train)) != 2 or len(np.unique(y_val)) != 2:
    raise ValueError("Both datasets must contain both classes.")

print("EXPERIMENT 5: PCA FEATURE REDUCTION")
print(f"Training images: {len(y_train)} | Validation images: {len(y_val)}")
print(f"Original DenseNet image features: {X_train.shape[1]}")
print("Fixed classifier: C=0.001, class_weight=balanced, threshold=0.50")
print("No test images are loaded or evaluated.\n")

def metrics(y, prob, threshold=0.50):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, prob)),
        "log_loss": float(log_loss(y, prob, labels=[0, 1])),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
    }

def classifier():
    return LogisticRegression(
        C=0.001, class_weight="balanced",
        solver="liblinear", max_iter=2000, random_state=42
    )

# None means no PCA, which reproduces the Experiment 1 baseline.
# PCA is fitted ONLY on training data because it is inside the pipeline.
component_options = [None, 20, 50, 100, 200]
rows = []
details = {}

for n_components in component_options:
    label = "No_PCA_baseline" if n_components is None else f"PCA_{n_components}"
    steps = [("scaler", StandardScaler())]
    if n_components is not None:
        steps.append(("pca", PCA(
            n_components=n_components, svd_solver="randomized", random_state=42
        )))
    steps.append(("classifier", classifier()))
    model = Pipeline(steps)
    model.fit(X_train, y_train)

    train_prob = model.predict_proba(X_train)[:, 1]
    val_prob = model.predict_proba(X_val)[:, 1]
    train_result = metrics(y_train, train_prob)
    val_result = metrics(y_val, val_prob)
    variance = (float(np.sum(model.named_steps["pca"].explained_variance_ratio_))
                if n_components is not None else 1.0)

    row = {
        "setting": label,
        "components": int(n_components) if n_components is not None else int(X_train.shape[1]),
        "explained_variance": variance,
        **{f"train_{k}": v for k, v in train_result.items()},
        **{f"validation_{k}": v for k, v in val_result.items()}
    }
    rows.append(row)
    details[label] = {"train": train_result, "validation": val_result,
                      "explained_variance": variance}
    print(f"{label} | explained variance={variance:.1%}")
    print(f"  TRAIN: ROC-AUC={train_result['roc_auc']:.4f}, log loss={train_result['log_loss']:.4f}")
    print(f"  VALIDATION: accuracy={val_result['accuracy']:.4f}, precision={val_result['precision']:.4f}, "
          f"recall={val_result['recall']:.4f}, F1={val_result['f1']:.4f}, "
          f"ROC-AUC={val_result['roc_auc']:.4f}, log loss={val_result['log_loss']:.4f}")
    print(f"  VALIDATION: TN={val_result['tn']}, FP={val_result['fp']}, "
          f"FN={val_result['fn']}, TP={val_result['tp']}\n")

    pd.DataFrame({"actual_T2D": y_val, "probability_T2D": val_prob,
                  "predicted_T2D": (val_prob >= 0.50).astype(int)}
                ).to_csv(OUTPUT / f"Experiment5_{label}_validation_predictions.csv", index=False)

comparison = pd.DataFrame(rows)
comparison_file = OUTPUT / "Experiment5_PCA_comparison.csv"
comparison.to_csv(comparison_file, index=False)

best = max(rows, key=lambda r: r["validation_roc_auc"])
summary_file = OUTPUT / "Experiment5_PCA_results.json"
summary_file.write_text(json.dumps({
    "experiment": "PCA feature reduction",
    "train_images": int(len(y_train)),
    "validation_images": int(len(y_val)),
    "original_features": int(X_train.shape[1]),
    "C": 0.001, "class_weight": "balanced", "threshold": 0.50,
    "test_set_evaluated": False,
    "best_validation_auc_setting": best["setting"],
    "results": details
}, indent=2), encoding="utf-8")

print(f"Highest validation ROC-AUC: {best['setting']} ({best['validation_roc_auc']:.4f})")
print("Saved comparison:", comparison_file)
print("Saved full results:", summary_file)
print("Note: This is exploratory validation comparison, NOT a final test result.")

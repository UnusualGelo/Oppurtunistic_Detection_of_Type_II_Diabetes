
import numpy as np
import pandas as pd
from pathlib import Path
import joblib

from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold,
    GridSearchCV,
    cross_val_predict
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve
)


# --------------------------------------------------
# STEP 1: Load our saved DenseNet-121 embeddings.
# --------------------------------------------------

data = np.load("outputs/densenet_embeddings.npz")

embeddings = data["embeddings"]
image_names = data["image_names"].astype(str)

print("Original images:", len(image_names))


# --------------------------------------------------
# STEP 2: Load clinical labels and CleanX results.
# --------------------------------------------------

clinical_data = pd.read_csv("data/Clinical_data (1).csv")
cleanx_data = pd.read_csv("data/report.csv")

# Match filenames to clinical information.
clinical_data["image_name"] = clinical_data["image_name"].str.strip()
cleanx_data["file"] = cleanx_data["file"].str.strip()

image_data = pd.DataFrame({
    "image_name": image_names
})

matched_data = image_data.merge(
    clinical_data,
    on="image_name",
    how="left",
    validate="one_to_one"
)

# Make sure all images have diabetes labels.
if matched_data["T2D"].isna().any():
    raise ValueError("Some images are missing T2D labels.")

y = matched_data["T2D"].astype(int).to_numpy()


# --------------------------------------------------
# STEP 3: Identify the 11 hazy images.
# --------------------------------------------------

hazy_images = set(
    cleanx_data.loc[
        cleanx_data["hazy_flag"] == True,
        "file"
    ]
)

# Keep images that were not flagged as hazy.
keep_images = np.array([
    name not in hazy_images
    for name in image_names
])

print("Hazy images removed:", np.sum(~keep_images))
print("Model B images:", np.sum(keep_images))


# --------------------------------------------------
# STEP 4: Recreate Model A's original train/test split.
# --------------------------------------------------

# The filename prefix is our provisional grouping key.
groups = matched_data["image_name"].str.split("_").str[0].to_numpy()

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_index, test_index = next(
    splitter.split(embeddings, y, groups=groups)
)

# Remove hazy images from each original partition.
train_index = train_index[keep_images[train_index]]
test_index = test_index[keep_images[test_index]]

X_train = embeddings[train_index]
X_test = embeddings[test_index]

y_train = y[train_index]
y_test = y[test_index]

train_groups = groups[train_index]
test_groups = groups[test_index]

assert set(train_groups).isdisjoint(set(test_groups))

print("\nTraining images:", len(X_train))
print("Testing images:", len(X_test))
print("Training T2D cases:", np.sum(y_train == 1))
print("Testing T2D cases:", np.sum(y_test == 1))


# --------------------------------------------------
# STEP 5: Train our logistic regression classifier.
# --------------------------------------------------

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        solver="liblinear",
        max_iter=2000,
        random_state=42
    ))
])

parameters = {
    "classifier__C": [0.001, 0.01, 0.1, 1, 10]
}

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

search = GridSearchCV(
    pipeline,
    parameters,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1
)

print("\nTraining Model B...")

search.fit(
    X_train,
    y_train,
    groups=train_groups
)

model = search.best_estimator_

print("Training completed!")
print("Best regularization C:", search.best_params_["classifier__C"])
print("Cross-validation ROC-AUC:", round(search.best_score_, 4))


# --------------------------------------------------
# STEP 6: Find the best classification threshold.
# --------------------------------------------------

cv_probabilities = cross_val_predict(
    model,
    X_train,
    y_train,
    groups=train_groups,
    cv=cv,
    method="predict_proba",
    n_jobs=-1
)[:, 1]

precision_values, recall_values, thresholds = precision_recall_curve(
    y_train,
    cv_probabilities
)

f1_values = (
    2 * precision_values[:-1] * recall_values[:-1]
    / (precision_values[:-1] + recall_values[:-1] + 1e-10)
)

best_index = np.argmax(f1_values)
best_threshold = thresholds[best_index]

print("Best threshold:", round(best_threshold, 4))


# --------------------------------------------------
# STEP 7: Evaluate Model B on the test images.
# --------------------------------------------------

probabilities = model.predict_proba(X_test)[:, 1]

predictions = (probabilities >= best_threshold).astype(int)

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)
auc = roc_auc_score(y_test, probabilities)

print("\n========== MODEL B RESULTS ==========")

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("ROC-AUC:", round(auc, 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))


# --------------------------------------------------
# STEP 8: Save Model B separately.
# --------------------------------------------------

output_folder = Path("outputs")
output_folder.mkdir(exist_ok=True)

joblib.dump(
    model,
    output_folder / "model_b_logistic_regression.joblib"
)

results = pd.DataFrame({
    "image_name": image_names[test_index],
    "actual_T2D": y_test,
    "predicted_T2D": predictions,
    "probability_T2D": probabilities
})

results.to_csv(
    output_folder / "model_b_predictions.csv",
    index=False
)

metrics = pd.DataFrame([{
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "roc_auc": auc,
    "best_C": search.best_params_["classifier__C"],
    "best_threshold": best_threshold,
    "training_images": len(X_train),
    "testing_images": len(X_test)
}])

metrics.to_csv(
    output_folder / "model_b_metrics.csv",
    index=False
)

print("\nModel B and results saved successfully!")

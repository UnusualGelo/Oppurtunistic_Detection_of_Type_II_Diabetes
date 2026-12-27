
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

# Load the saved DenseNet-121 features.
data = np.load("outputs/densenet_embeddings.npz")


embeddings = data["embeddings"]
image_names = data["image_names"].astype(str)

print("Original images:", len(image_names))


# --------------------------------------------------
# STEP 2: Load clinical labels and teammate exclusion list.
# --------------------------------------------------

clinical_data = pd.read_csv("data/Clinical_data (1).csv")
filter_data = pd.read_csv("data/split_with_haziness_exclusion.csv")

clinical_data["image_name"] = clinical_data["image_name"].str.strip()
filter_data["image_name"] = filter_data["image_name"].str.strip()

image_data = pd.DataFrame({"image_name": image_names})
matched_data = image_data.merge(
    clinical_data,
    on="image_name",
    how="left",
    validate="one_to_one"
)

if matched_data["T2D"].isna().any():
    raise ValueError("Some images are missing T2D labels.")

y = matched_data["T2D"].astype(int).to_numpy()

# --------------------------------------------------
# STEP 3: Exclude the teammate's 50 flagged images.
# --------------------------------------------------

if filter_data["image_name"].duplicated().any():
    raise ValueError("Duplicate filenames found in the exclusion CSV.")

# Accept boolean values or True/False strings from the CSV.
excluded_rows = filter_data["exclude_lowest50"].astype(str).str.strip().str.lower() == "true"
excluded_images = set(filter_data.loc[excluded_rows, "image_name"])

if len(excluded_images) != 50:
    raise ValueError(f"Expected 50 excluded images, found {len(excluded_images)}.")

keep_images = np.array([name not in excluded_images for name in image_names])

missing_exclusions = excluded_images - set(image_names)
print("Flagged images found in embeddings:", np.sum(~keep_images))
print("Flagged images missing from embeddings:", len(missing_exclusions))
print("Model C images:", np.sum(keep_images))

# Stop if an exclusion is missing so the comparison is transparent.
if missing_exclusions:
    print("Missing filenames:", sorted(missing_exclusions))


# --------------------------------------------------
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

# Remove the flagged images from each original partition.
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

print("\nTraining Model C...")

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


# Calculate the F1 score for each possible threshold.
f1_values = (
    2 * precision_values[:-1] * recall_values[:-1]
    / (precision_values[:-1] + recall_values[:-1] + 1e-10)
)

# Find the threshold with the highest F1 score.
best_index = np.argmax(f1_values)

# Save the best threshold.
best_threshold = thresholds[best_index]

# Display the selected threshold.
print("Best threshold:", round(best_threshold, 4))


# --------------------------------------------------
# STEP 7: Evaluate Model C on the test images.
# --------------------------------------------------

# Get the predicted probabilities for the testing images.
probabilities = model.predict_proba(X_test)[:, 1]

# Convert probabilities into positive or negative predictions.
predictions = (probabilities >= best_threshold).astype(int)

# Calculate the model's performance.
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)
auc = roc_auc_score(y_test, probabilities)

# Display the evaluation results.
print("\n========== MODEL C RESULTS ==========")

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("ROC-AUC:", round(auc, 4))

# Display the confusion matrix.
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Display the detailed classification report.
print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

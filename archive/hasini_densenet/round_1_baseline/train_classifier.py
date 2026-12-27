
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV,
    StratifiedGroupKFold,
    GroupShuffleSplit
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
    classification_report
)
import joblib

from sklearn.model_selection import cross_val_predict
from sklearn.metrics import precision_recall_curve

# --------------------------------------------------
# STEP 1: Load the saved DenseNet-121 embeddings.
# --------------------------------------------------

embedding_file = Path("outputs/densenet_embeddings.npz")

data = np.load(embedding_file)

embeddings = data["embeddings"]
image_names = data["image_names"].astype(str)

print("Embeddings loaded:", embeddings.shape)


# --------------------------------------------------
# STEP 2: Load the clinical data.
# --------------------------------------------------

clinical_data = pd.read_csv("data/Clinical_data (1).csv")

# Keep only the columns needed for our experiment.
clinical_data["image_name"] = clinical_data["image_name"].astype(str)

# Make sure each image has exactly one clinical record.
if clinical_data["image_name"].duplicated().any():
    raise ValueError("Duplicate image names found in clinical data.")

# Make sure the embedding file has no duplicate images.
if len(set(image_names)) != len(image_names):
    raise ValueError("Duplicate image names found in embeddings.")

# Create a table containing the embedding filenames.
image_data = pd.DataFrame({"image_name": image_names})

# Match each image with its clinical information.
matched_data = image_data.merge(
    clinical_data,
    on="image_name",
    how="left",
    validate="one_to_one"
)

# Check that every image has a diabetes label.
if matched_data["T2D"].isna().any():
    raise ValueError("Some images are missing T2D labels.")

# Separate the image features and diabetes labels.
X = embeddings
y = matched_data["T2D"].astype(int).to_numpy()

# Make sure the labels are binary.
if not set(np.unique(y)).issubset({0, 1}):
    raise ValueError("T2D labels must be 0 or 1.")

print("Matched images:", len(y))
print("No diabetes:", np.sum(y == 0))
print("Type 2 diabetes:", np.sum(y == 1))


# --------------------------------------------------
# STEP 3: Check whether patients have multiple images.
# --------------------------------------------------

# If a patient ID column exists, use it to prevent
# images from the same patient appearing in both sets.
patient_columns = [
    "patient_id",
    "PatientID",
    "patient_ID",
    "subject_id",
    "subject_ID"
]

patient_column = next(
    (col for col in patient_columns if col in matched_data.columns),
    None
)

# Use the image identifier as a fallback grouping key.
# For names such as CXR1001_IM-0004-1001.png,
# the first part is treated as the study/patient identifier.
filename_groups = (
    matched_data["image_name"]
    .str.split("_")
    .str[0]
)

if patient_column is not None:
    groups = matched_data[patient_column].astype(str).to_numpy()
    print("Grouping by:", patient_column)
else:
    groups = filename_groups.to_numpy()
    print("Grouping by filename prefix (verify this represents patients).")

# Count how many images share the same group.
print("Unique groups:", len(np.unique(groups)))

# Warn if grouping information is uncertain.
if patient_column is None:
    print("WARNING: Verify that the filename prefix identifies patients.")
    print("Otherwise, the split may not prevent patient leakage.")


# --------------------------------------------------
# STEP 4: Split the data into training and testing.
# --------------------------------------------------

# Reserve approximately 20% of patients for testing.
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_index, test_index = next(
    splitter.split(X, y, groups=groups)
)

X_train = X[train_index]
X_test = X[test_index]

y_train = y[train_index]
y_test = y[test_index]

train_groups = groups[train_index]
test_groups = groups[test_index]

# Make sure the same group is not in both sets.
assert set(train_groups).isdisjoint(set(test_groups))

# Check that both classes are present.
if len(np.unique(y_train)) != 2 or len(np.unique(y_test)) != 2:
    raise ValueError(
        "Train/test split is missing a class. "
        "Try a different random_state."
    )

print("\nTraining images:", len(X_train))
print("Testing images:", len(X_test))
print("Training diabetes cases:", np.sum(y_train == 1))
print("Testing diabetes cases:", np.sum(y_test == 1))


# --------------------------------------------------
# STEP 5: Build our logistic regression classifier.
# --------------------------------------------------

# StandardScaler adjusts the numerical feature scales.
# LogisticRegression learns how features relate to T2D.
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
  
        solver="liblinear",
        max_iter=2000,
        random_state=42
    ))
])

# Test different regularization strengths.
parameters = {
    "classifier__C": [0.001, 0.01, 0.1, 1, 10]
}

# Use patient-group-aware cross-validation.
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Tune the model using ROC-AUC.
search = GridSearchCV(
    estimator=pipeline,
    param_grid=parameters,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1
)

print("\nTraining logistic regression...")

search.fit(
    X_train,
    y_train,
    groups=train_groups
)

# Keep the best model found during cross-validation.
model = search.best_estimator_

print("Training completed!")
print("Best regularization C:", search.best_params_["classifier__C"])
print("Best cross-validation ROC-AUC:", round(search.best_score_, 4))


# Generate predictions using cross-validation on training data.
cv_probabilities = cross_val_predict(
    model,
    X_train,
    y_train,
    groups=train_groups,
    cv=cv,
    method="predict_proba",
    n_jobs=-1
)[:, 1]

# Calculate precision and recall at different thresholds.
precision_values, recall_values, thresholds = precision_recall_curve(
    y_train,
    cv_probabilities
)

# Calculate F1 scores for each threshold.
f1_values = (
    2 * precision_values[:-1] * recall_values[:-1]
    / (precision_values[:-1] + recall_values[:-1] + 1e-10)
)

# Find the threshold with the highest cross-validated F1 score.
best_index = np.argmax(f1_values)
best_threshold = thresholds[best_index]

print("\nBest threshold:", round(best_threshold, 4))
print("Cross-validated F1:", round(f1_values[best_index], 4))



# --------------------------------------------------
# STEP 6: Make predictions on the test set.
# --------------------------------------------------


# Get the predicted probability of T2D for each test image.
probabilities = model.predict_proba(X_test)[:, 1]

# Use our cross-validated threshold to classify each image.
predictions = (probabilities >= best_threshold).astype(int)



# --------------------------------------------------
# STEP 7: Evaluate our model.
# --------------------------------------------------

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)
auc = roc_auc_score(y_test, probabilities)

print("\n========== MODEL RESULTS ==========")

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
# STEP 8: Save the trained model and results.
# --------------------------------------------------

output_folder = Path("outputs")
output_folder.mkdir(exist_ok=True)

# Save the trained logistic regression pipeline.
joblib.dump(
    model,
    output_folder / "t2d_logistic_regression.joblib"
)

# Save the predictions for the held-out test images.
results = pd.DataFrame({
    "image_name": image_names[test_index],
    "actual_T2D": y_test,
    "predicted_T2D": predictions,
    "probability_T2D": probabilities
})

results.to_csv(
    output_folder / "test_predictions.csv",
    index=False
)

# Save a summary of the evaluation metrics.
metrics = pd.DataFrame([{
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "roc_auc": auc,
    "best_C": search.best_params_["classifier__C"],
    "cv_roc_auc": search.best_score_,
    "training_images": len(X_train),
    "testing_images": len(X_test),
    "best_threshold": best_threshold,
}])

metrics.to_csv(
    output_folder / "model_metrics.csv",
    index=False
)

print("\nModel and results saved successfully!")

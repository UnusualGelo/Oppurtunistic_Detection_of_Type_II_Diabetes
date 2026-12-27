import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import cross_val_predict
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
# Load the saved DenseNet-121 embeddings from Round 1.
embedding_file = Path("outputs/densenet_embeddings.npz")

data = np.load(embedding_file)

# Get the extracted X-ray features and their filenames.
embeddings = data["embeddings"]
image_names = data["image_names"].astype(str)

print("Embeddings loaded:", embeddings.shape)

# --------------------------------------------------
# STEP 3: Load the clinical data to get T2D labels.
# --------------------------------------------------

clinical_data = pd.read_csv("data/Clinical_data (1).csv")

# Make sure image names are stored as text.
clinical_data["image_name"] = clinical_data["image_name"].astype(str)

# Match each X-ray with its diabetes label.
image_data = pd.DataFrame({"image_name": image_names})

matched_data = image_data.merge(
    clinical_data[["image_name", "T2D"]],
    on="image_name",
    how="left",
    validate="one_to_one"
)

# Check that every X-ray has a diabetes label.
if matched_data["T2D"].isna().any():
    raise ValueError("Some images are missing T2D labels.")

# Store the image features and diabetes labels.
X = embeddings
y = matched_data["T2D"].astype(int).to_numpy()

print("Matched images:", len(y))
print("Non-diabetic:", np.sum(y == 0))
print("Diabetic:", np.sum(y == 1))

from sklearn.model_selection import GroupShuffleSplit

# Group images using the filename prefix, just like Round 1.
groups = matched_data["image_name"].str.split("_").str[0].to_numpy()

# Use the same split settings as our original model.
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

# Separate the images into training and testing sets.
train_index, test_index = next(
    splitter.split(X, y, groups=groups)
)

X_train = X[train_index]
X_test = X[test_index]

y_train = y[train_index]
y_test = y[test_index]

train_groups = groups[train_index]
test_groups = groups[test_index]

# Make sure no group appears in both sets.
assert set(train_groups).isdisjoint(set(test_groups))

print("\nTraining images:", len(X_train))
print("Testing images:", len(X_test))
print("Testing diabetic cases:", np.sum(y_test == 1))

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV

# --------------------------------------------------
# STEP 5: Build and train our SVM classifier.
# --------------------------------------------------

# Scale the features before training the SVM.
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", SVC(
        kernel="rbf",
        probability=True,
        random_state=42
    ))
])

# Try different SVM settings to find the best combination.
parameters = {
    "classifier__C": [0.1, 1, 10],
    "classifier__gamma": ["scale", 0.001, 0.01]
}

# Use the same cross-validation method as Round 1.
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Find the settings that give the highest ROC-AUC.
search = GridSearchCV(
    estimator=pipeline,
    param_grid=parameters,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1
)

print("\nTraining SVM...")

search.fit(
    X_train,
    y_train,
    groups=train_groups
)

# Save the best-performing SVM model.
model = search.best_estimator_

print("\nTraining completed!")
print("Best settings:", search.best_params_)
print("Best cross-validation ROC-AUC:", round(search.best_score_, 4))

# --------------------------------------------------
# STEP 6: Find the best classification threshold.
# --------------------------------------------------

# Get predictions from cross-validation on training data.
cv_probabilities = cross_val_predict(
    model,
    X_train,
    y_train,
    groups=train_groups,
    cv=cv,
    method="predict_proba",
    n_jobs=-1
)[:, 1]

# Calculate precision and recall for different thresholds.
precision_values, recall_values, thresholds = precision_recall_curve(
    y_train,
    cv_probabilities
)

# Calculate the F1 score for each threshold.
f1_values = (
    2 * precision_values[:-1] * recall_values[:-1]
    / (precision_values[:-1] + recall_values[:-1] + 1e-10)
)

# Select the threshold with the highest F1 score.
best_index = np.argmax(f1_values)
best_threshold = thresholds[best_index]

print("\nBest threshold:", round(best_threshold, 4))
print("Cross-validated F1:", round(f1_values[best_index], 4))

# --------------------------------------------------
# STEP 7: Test our SVM model.
# --------------------------------------------------

# Get the predicted probabilities for the test images.
probabilities = model.predict_proba(X_test)[:, 1]

# Classify each image using our selected threshold.
predictions = (probabilities >= best_threshold).astype(int)

# Calculate the evaluation metrics.
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, zero_division=0)
recall = recall_score(y_test, predictions, zero_division=0)
f1 = f1_score(y_test, predictions, zero_division=0)
auc = roc_auc_score(y_test, probabilities)

# Display our final results.
print("\n========== ROUND 2 SVM RESULTS ==========")

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("ROC-AUC:", round(auc, 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))
"""Experiment 1: Create image-only train/validation/test datasets (about 60/20/20).

Run from the same project folder as train_classifier.py.
The clinical CSV supplies T2D labels (and, if present, patient IDs) ONLY.
No clinical metadata is used as model features.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# STEP 1: Find the same input files used by our original model.
embedding_file = Path("outputs/densenet_embeddings.npz")
clinical_file = Path("data/Clinical_data (1).csv")
output_folder = Path("outputs")

# These alternate paths allow running the file with the uploaded copies.
if not embedding_file.exists():
    embedding_file = Path(__file__).resolve().parent / "densenet_embeddings(2).npz"
if not clinical_file.exists():
    clinical_file = Path(__file__).resolve().parent / "Clinical_data (1)(1).csv"

if not embedding_file.exists() or not clinical_file.exists():
    raise FileNotFoundError("Could not find the embeddings or clinical CSV. Check the file paths at the top.")

# STEP 2: Load image features and match each image to its diabetes label.
with np.load(embedding_file) as data:
    X = data["embeddings"]
    image_names = data["image_names"].astype(str)

clinical_data = pd.read_csv(clinical_file)
clinical_data["image_name"] = clinical_data["image_name"].astype(str)

if len(np.unique(image_names)) != len(image_names):
    raise ValueError("Duplicate image names in the embedding file.")
if clinical_data["image_name"].duplicated().any():
    raise ValueError("Duplicate image names in the clinical CSV.")

matched_data = pd.DataFrame({"image_name": image_names}).merge(
    clinical_data, on="image_name", how="left", validate="one_to_one"
)
if matched_data["T2D"].isna().any():
    raise ValueError("Some images do not have a T2D label.")

y = matched_data["T2D"].astype(int).to_numpy()
if set(np.unique(y)) != {0, 1}:
    raise ValueError("Expected both T2D classes, labeled 0 and 1.")

# STEP 3: Use the same grouping rule as our original model.
patient_columns = ["patient_id", "PatientID", "patient_ID", "subject_id", "subject_ID"]
patient_column = next((col for col in patient_columns if col in matched_data.columns), None)
if patient_column is not None:
    if matched_data[patient_column].isna().any():
        raise ValueError("Some patient IDs are missing.")
    groups = matched_data[patient_column].astype(str).to_numpy()
    print("Grouping by:", patient_column)
else:
    groups = matched_data["image_name"].str.split("_").str[0].to_numpy()
    print("Grouping by filename prefix.")
    print("WARNING: Confirm that filename prefixes represent patients/studies.")

# STEP 4: Recreate the original held-out test set (approximately 20%).
test_splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
train_val_index, test_index = next(test_splitter.split(X, y, groups=groups))

# STEP 5: Take 25% of the remaining 80% for validation (about 20% overall).
validation_splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
train_local_index, val_local_index = next(
    validation_splitter.split(
        X[train_val_index], y[train_val_index], groups=groups[train_val_index]
    )
)

# Convert local positions back to positions in the full dataset.
train_index = train_val_index[train_local_index]
val_index = train_val_index[val_local_index]

# STEP 6: Build the three separate datasets.
X_train, y_train, train_groups = X[train_index], y[train_index], groups[train_index]
X_val, y_val, val_groups = X[val_index], y[val_index], groups[val_index]
X_test, y_test, test_groups = X[test_index], y[test_index], groups[test_index]

# STEP 7: Make sure no images or groups appear in more than one set.
assert len(train_index) + len(val_index) + len(test_index) == len(X)
assert set(train_index).isdisjoint(val_index)
assert set(train_index).isdisjoint(test_index)
assert set(val_index).isdisjoint(test_index)
assert set(train_groups).isdisjoint(val_groups)
assert set(train_groups).isdisjoint(test_groups)
assert set(val_groups).isdisjoint(test_groups)

for name, labels in [("training", y_train), ("validation", y_val), ("testing", y_test)]:
    if len(np.unique(labels)) != 2:
        raise ValueError(f"The {name} set is missing one of the diabetes classes.")

# STEP 8: Display the actual sizes and class counts.
print("\nEXPERIMENT 1: DATA SPLIT")
print("Total images:", len(X))
for name, labels in [("Training", y_train), ("Validation", y_val), ("Testing", y_test)]:
    print(f"{name}: {len(labels)} images ({len(labels)/len(X):.1%}) | "
          f"No diabetes: {np.sum(labels == 0)} | T2D: {np.sum(labels == 1)}")
print("Group overlap check: PASSED")

# STEP 9: Save the split indices, features, labels, and image names.
output_folder.mkdir(parents=True, exist_ok=True)
output_file = output_folder / "updated_DataSplit_60_20_20.npz"
np.savez_compressed(
    output_file,
    train_index=train_index, val_index=val_index, test_index=test_index,
    X_train=X_train, X_val=X_val, X_test=X_test,
    y_train=y_train, y_val=y_val, y_test=y_test,
    train_names=image_names[train_index],
    val_names=image_names[val_index],
    test_names=image_names[test_index],
    train_groups=train_groups, val_groups=val_groups, test_groups=test_groups,
)
print("Saved dataset to:", output_file)
print("Next: Train the classifier using training data and evaluate settings on validation data.")

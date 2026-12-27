
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchxrayvision as xrv

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    precision_recall_curve
)


# --------------------------------------------------
# STEP 1: Set up our experiment.
# --------------------------------------------------

# Use the same random seed for reproducible results.
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Use a GPU if available, otherwise use the CPU.
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# Set the training settings.
EPOCHS = 3
BATCH_SIZE = 8
LEARNING_RATE = 0.00001

# Set our file locations.
image_folder = Path("frontal xrays/frontal xrays")
clinical_file = Path("data/Clinical_data (1).csv")
embedding_file = Path("outputs/densenet_embeddings.npz")
output_folder = Path("outputs")

output_folder.mkdir(exist_ok=True)


# --------------------------------------------------
# STEP 2: Load image names and T2D labels.
# --------------------------------------------------

# Load the original image names to preserve Round 1 ordering.
saved_data = np.load(embedding_file)

image_names = saved_data["image_names"].astype(str)

# Load the clinical data.
clinical_data = pd.read_csv(clinical_file)

clinical_data["image_name"] = (
    clinical_data["image_name"].astype(str)
)

# Match each X-ray with its T2D label.
image_data = pd.DataFrame({
    "image_name": image_names
})

matched_data = image_data.merge(
    clinical_data[["image_name", "T2D"]],
    on="image_name",
    how="left",
    validate="one_to_one"
)

# Check that every image has a label.
if matched_data["T2D"].isna().any():
    raise ValueError("Some X-rays are missing T2D labels.")

matched_data["T2D"] = matched_data["T2D"].astype(int)

# Check that all original images still exist.
for name in matched_data["image_name"]:
    if not (image_folder / name).is_file():
        raise FileNotFoundError(image_folder / name)

print("\nTotal matched images:", len(matched_data))
print("Non-diabetic:", sum(matched_data["T2D"] == 0))
print("Diabetic:", sum(matched_data["T2D"] == 1))


# --------------------------------------------------
# STEP 3: Recreate the Round 1 train/test split.
# --------------------------------------------------

# Group images using the same filename rule as Round 1.
groups = (
    matched_data["image_name"]
    .str.split("_")
    .str[0]
    .to_numpy()
)

labels = matched_data["T2D"].to_numpy()

# Use the same test split as our original experiment.
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_index, test_index = next(
    splitter.split(matched_data, labels, groups=groups)
)

train_data = matched_data.iloc[train_index].reset_index(drop=True)
test_data = matched_data.iloc[test_index].reset_index(drop=True)

# Check that the groups do not overlap.
assert set(groups[train_index]).isdisjoint(
    set(groups[test_index])
)

print("\nTraining images:", len(train_data))
print("Testing images:", len(test_data))

# Verify that our test images match Round 1, if saved.
original_predictions = output_folder / "test_predictions.csv"

if original_predictions.exists():
    original_test = pd.read_csv(original_predictions)

    if "image_name" in original_test.columns:
        old_names = set(original_test["image_name"].astype(str))
        new_names = set(test_data["image_name"])

        if old_names != new_names:
            raise ValueError(
                "The test images do not match Round 1."
            )

        print("Round 1 test images verified!")


# --------------------------------------------------
# STEP 4: Create a validation set from training data.
# --------------------------------------------------

# Keep the test images separate from all training decisions.
train_groups = (
    train_data["image_name"]
    .str.split("_")
    .str[0]
    .to_numpy()
)

validation_splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

fit_index, validation_index = next(
    validation_splitter.split(
        train_data,
        train_data["T2D"],
        groups=train_groups
    )
)

fit_data = train_data.iloc[fit_index].reset_index(drop=True)

validation_data = (
    train_data.iloc[validation_index].reset_index(drop=True)
)

print("\nFine-tuning images:", len(fit_data))
print("Validation images:", len(validation_data))

print("Fine-tuning positives:", sum(fit_data["T2D"] == 1))
print("Validation positives:", sum(validation_data["T2D"] == 1))


# --------------------------------------------------
# STEP 5: Prepare our chest X-ray images.
# --------------------------------------------------

# Use the same transforms as Round 1.
preprocess = xrv.datasets.XRayCenterCrop()
resize = xrv.datasets.XRayResizer(224)


class ChestXrayDataset(Dataset):

    def __init__(self, data):
        self.data = data.reset_index(drop=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        # Get the image filename and its label.
        row = self.data.iloc[index]

        image_path = image_folder / row["image_name"]

        # Open the X-ray as a grayscale image.
        image = Image.open(image_path).convert("L")

        # Convert the image into a NumPy array.
        image_array = np.array(image).astype(np.float32)

        # Normalize using the same method as Round 1.
        image_array = xrv.datasets.normalize(image_array, 255)

        # Add the channel dimension.
        image_array = image_array[None, :, :]

        # Crop and resize the image.
        image_array = preprocess(image_array)
        image_array = resize(image_array)

        # Convert the image into a PyTorch tensor.
        image_tensor = torch.from_numpy(
            np.ascontiguousarray(image_array)
        ).float()

        # Convert the T2D label into a tensor.
        label = torch.tensor(
            float(row["T2D"]),
            dtype=torch.float32
        )

        return image_tensor, label


# Create datasets for training, validation, and testing.
fit_dataset = ChestXrayDataset(fit_data)
validation_dataset = ChestXrayDataset(validation_data)
test_dataset = ChestXrayDataset(test_data)

# Create batches of images.
fit_loader = DataLoader(
    fit_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# --------------------------------------------------
# STEP 6: Load our pretrained DenseNet-121.
# --------------------------------------------------

# Load the same pretrained model used in Round 1.
model = xrv.models.DenseNet(
    weights="densenet121-res224-all"
)

# Freeze all pretrained layers first.
for parameter in model.parameters():
    parameter.requires_grad = False

# Unfreeze only the final DenseNet feature block.
for parameter in model.features.denseblock4.parameters():
    parameter.requires_grad = True

# Also unfreeze the final normalization layer.
for parameter in model.features.norm5.parameters():
    parameter.requires_grad = True


# --------------------------------------------------
# STEP 7: Add a new T2D classification head.
# --------------------------------------------------

class FineTunedDenseNet(nn.Module):

    def __init__(self, backbone):
        super().__init__()

        # Use the pretrained DenseNet feature extractor.
        self.features = backbone.features

        # Create a new classifier for T2D prediction.
        self.classifier = nn.Linear(1024, 1)

    def forward(self, images):

        # Extract features from each X-ray.
        features = self.features(images)

        # Apply the same activation used in Round 1.
        features = torch.relu(features)

        # Convert feature maps into 1,024 values.
        features = nn.functional.adaptive_avg_pool2d(
            features, (1, 1)
        )

        features = torch.flatten(features, start_dim=1)

        # Produce one prediction score per image.
        scores = self.classifier(features)

        return scores.squeeze(1)


# Build our fine-tuning model.
model = FineTunedDenseNet(model)
model = model.to(device)

# Confirm that only selected layers can be updated.
trainable_parameters = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("\nTrainable parameters:", trainable_parameters)


# --------------------------------------------------
# STEP 8: Set up training.
# --------------------------------------------------

# Calculate class weighting using training images only.
positive_count = sum(fit_data["T2D"] == 1)
negative_count = sum(fit_data["T2D"] == 0)

if positive_count == 0 or negative_count == 0:
    raise ValueError("Both classes are needed for training.")

positive_weight = torch.tensor(
    [negative_count / positive_count],
    dtype=torch.float32,
    device=device
)

# Use weighted loss because our dataset has more negatives.
loss_function = nn.BCEWithLogitsLoss(
    pos_weight=positive_weight
)

# Update only the layers we allowed to train.
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LEARNING_RATE
)


# --------------------------------------------------
# STEP 9: Create a function to get model predictions.
# --------------------------------------------------

def get_probabilities(model, loader):

    # Switch to evaluation mode.
    model.eval()

    all_probabilities = []
    all_labels = []

    # Do not update model weights during evaluation.
    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)

            # Get the model's prediction scores.
            scores = model(images)

            # Convert scores into values between 0 and 1.
            probabilities = torch.sigmoid(scores)

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

            all_labels.extend(
                labels.numpy()
            )

    return (
        np.array(all_probabilities),
        np.array(all_labels).astype(int)
    )


# --------------------------------------------------
# STEP 10: Fine-tune DenseNet-121.
# --------------------------------------------------

best_auc = -1
best_state = None
best_epoch = 0

print("\nStarting fine-tuning...")

for epoch in range(EPOCHS):

    # Switch to training mode.
    model.train()

    # Keep frozen layers' BatchNorm statistics unchanged.
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()

    total_loss = 0

    # Train using batches of chest X-rays.
    for batch_number, (images, labels) in enumerate(fit_loader):

        images = images.to(device)
        labels = labels.to(device)

        # Clear gradients from the previous batch.
        optimizer.zero_grad()

        # Get the prediction scores.
        scores = model(images)

        # Calculate the training loss.
        loss = loss_function(scores, labels)

        # Update the trainable model weights.
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)

        # Show progress after every 10 batches.
if (batch_number + 1) % 10 == 0:
    print(
        f"Epoch {epoch + 1}: "
        f"Processed {batch_number + 1}/{len(fit_loader)} batches",
        flush=True
    )

    average_loss = total_loss / len(fit_dataset)

    # Evaluate on validation images after each epoch.
    validation_probabilities, validation_labels = (
        get_probabilities(model, validation_loader)
    )

    validation_auc = roc_auc_score(
        validation_labels,
        validation_probabilities
    )

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Loss: {average_loss:.4f} | "
        f"Validation AUC: {validation_auc:.4f}"
    )

    # Remember the model with the best validation AUC.
    if validation_auc > best_auc:

        best_auc = validation_auc
        best_epoch = epoch + 1

        best_state = copy.deepcopy(model.state_dict())


# --------------------------------------------------
# STEP 11: Restore our best fine-tuned model.
# --------------------------------------------------

# Load the best model instead of the last epoch.
model.load_state_dict(best_state)

print("\nBest epoch:", best_epoch)
print("Best validation ROC-AUC:", round(best_auc, 4))


# --------------------------------------------------
# STEP 12: Select a threshold using validation data.
# --------------------------------------------------

validation_probabilities, validation_labels = (
    get_probabilities(model, validation_loader)
)

precision_values, recall_values, thresholds = (
    precision_recall_curve(
        validation_labels,
        validation_probabilities
    )
)

# Calculate F1 for each possible threshold.
f1_values = (
    2 * precision_values[:-1] * recall_values[:-1]
    / (
        precision_values[:-1]
        + recall_values[:-1]
        + 1e-10
    )
)

# Find the threshold with the highest validation F1.
best_index = np.argmax(f1_values)
best_threshold = thresholds[best_index]

print("Best validation threshold:", round(best_threshold, 4))
print("Best validation F1:", round(f1_values[best_index], 4))


# --------------------------------------------------
# STEP 13: Evaluate the untouched test images.
# --------------------------------------------------

test_probabilities, test_labels = (
    get_probabilities(model, test_loader)
)

# Apply the threshold selected from validation data.
test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

# Calculate our final metrics.
accuracy = accuracy_score(
    test_labels, test_predictions
)

precision = precision_score(
    test_labels, test_predictions, zero_division=0
)

recall = recall_score(
    test_labels, test_predictions, zero_division=0
)

f1 = f1_score(
    test_labels, test_predictions, zero_division=0
)

auc = roc_auc_score(
    test_labels, test_probabilities
)

tn, fp, fn, tp = confusion_matrix(
    test_labels,
    test_predictions,
    labels=[0, 1]
).ravel()

print("\n========== ROUND 2 FINE-TUNED RESULTS ==========")

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("ROC-AUC:", round(auc, 4))

print("\nConfusion Matrix:")
print(f"TN: {tn}, FP: {fp}")
print(f"FN: {fn}, TP: {tp}")


# --------------------------------------------------
# STEP 14: Save our fine-tuned model and results.
# --------------------------------------------------

# Save the best model weights and training settings.
torch.save(
    {
        "model_state_dict": model.state_dict(),
        "best_epoch": best_epoch,
        "validation_auc": best_auc,
        "threshold": float(best_threshold),
        "seed": SEED
    },
    output_folder / "round2_finetuned_densenet.pth"
)

# Save individual predictions for all test images.
prediction_data = pd.DataFrame({
    "image_name": test_data["image_name"],
    "actual_T2D": test_labels,
    "predicted_T2D": test_predictions,
    "probability": test_probabilities
})

prediction_data.to_csv(
    output_folder / "round2_finetuned_predictions.csv",
    index=False
)

# Save the final evaluation metrics.
metrics_data = pd.DataFrame([{
    "model": "Fine-tuned DenseNet-121",
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1": f1,
    "roc_auc": auc,
    "TN": tn,
    "FP": fp,
    "FN": fn,
    "TP": tp,
    "threshold": best_threshold,
    "best_epoch": best_epoch,
    "validation_auc": best_auc
}])

metrics_data.to_csv(
    output_folder / "round2_finetuned_metrics.csv",
    index=False
)

print("\nFine-tuned model saved successfully!")
print("Predictions and metrics saved in outputs/")


import torch
import torchxrayvision as xrv
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image


# Prepare chest X-rays using TorchXRayVision's image transforms.
preprocess = xrv.datasets.XRayCenterCrop()

resize = xrv.datasets.XRayResizer(224)



# Load the pretrained DenseNet-121 chest X-ray model.
model = xrv.models.DenseNet(weights="densenet121-res224-all") 

# Set the model to evaluation mode.
model.eval()

# Confirm that the model loaded successfully.
print("DenseNet-121 is ready!")

# Find the folder containing our chest X-ray images.
image_folder = Path("frontal xrays/frontal xrays")

# Find all PNG images in the folder.
images = sorted(image_folder.glob("*.png"))

# Display the total number of images found.
print("Total X-ray images:", len(images))


# Open the first chest X-ray as a grayscale image.
image = Image.open(images[0]).convert("L")


# Convert the grayscale image into a NumPy array.
image_array = np.array(image).astype(np.float32)

# Normalize pixel values for the pretrained model.
image_array = xrv.datasets.normalize(image_array, 255)

# Add the channel dimension before preprocessing.
image_array = image_array[None, :, :]

# Crop the image into a square.
image_array = preprocess(image_array)

# Resize the image to 224 by 224 pixels.
image_array = resize(image_array)


# Convert the image into a PyTorch tensor.
image_tensor = torch.from_numpy(image_array)

# Add the batch dimension.
image_tensor = image_tensor.unsqueeze(0)

# Check the image dimensions.
print("Image tensor shape:", image_tensor.shape)


# Extract image features without updating the pretrained model.
with torch.no_grad():
    features = model.features(image_tensor)

# Combine the spatial features into one value per feature channel.
embeddings = torch.nn.functional.adaptive_avg_pool2d(features, (1, 1))

# Convert the features into a single list of numbers.
embeddings = embeddings.flatten(start_dim=1)

# Display the size of our embedding.
print("Embedding shape:", embeddings.shape)


# Store the extracted features from each X-ray.
all_embeddings = []

# Store the filename associated with each embedding.
all_image_names = []


# Go through each chest X-ray image.
for image_path in images:

    # Open the X-ray as a grayscale image.
    image = Image.open(image_path).convert("L")

    # Convert the image into a NumPy array.
    image_array = np.array(image).astype(np.float32)

    # Normalize the image for DenseNet-121.
    image_array = xrv.datasets.normalize(image_array, 255)

    # Add the channel dimension.
    image_array = image_array[None, :, :]

    # Crop and resize the image.
    image_array = preprocess(image_array)
    image_array = resize(image_array)

    # Convert the image into a PyTorch tensor.
    image_tensor = torch.from_numpy(image_array).unsqueeze(0)

    # Extract the features without training the model.
    with torch.no_grad():
        features = model.features(image_tensor)
        features = torch.nn.functional.relu(features, inplace=False)
        embedding = torch.nn.functional.adaptive_avg_pool2d(features, (1, 1))
        embedding = embedding.flatten(start_dim=1)

    # Save the extracted features and the image filename.
    all_embeddings.append(embedding.squeeze(0).numpy())
    all_image_names.append(image_path.name)

    # Show our progress.
    if len(all_embeddings) % 50 == 0:
        print("Processed", len(all_embeddings), "of", len(images), "X-rays")


# Convert our list of embeddings into a NumPy array.
all_embeddings = np.array(all_embeddings)

# Create a folder to store the extracted features.
output_folder = Path("outputs")
output_folder.mkdir(exist_ok=True)

# Save the embeddings and their corresponding filenames.
np.savez_compressed(
    output_folder / "densenet_embeddings.npz",
    embeddings=all_embeddings,
    image_names=np.array(all_image_names)
)

# Confirm that the embeddings were saved.
print("All embeddings saved successfully!")
print("Final embeddings shape:", all_embeddings.shape)

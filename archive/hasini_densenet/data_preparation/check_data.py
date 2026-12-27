
from pathlib import Path
import pandas as pd

# Find the folder containing our chest X-ray images.
image_folder = Path("frontal xrays/frontal xrays")

# Read the clinical dataset containing the diabetes labels.
clinical_data = pd.read_csv("data/Clinical_data (1).csv")

# Find all PNG images in the folder.
images = list(image_folder.glob("*.png"))

# Get the filenames of all the images.
image_names = {image.name for image in images}

# Match the clinical records with the available X-ray images.
matched_data = clinical_data[
    clinical_data["image_name"].isin(image_names)
].copy()

# Count the number of patients in each diabetes category.
diabetes_counts = matched_data["T2D"].value_counts()

# Display the results.
print("Total X-ray images:", len(images))
print("Total clinical records:", len(clinical_data))
print("Matched images:", len(matched_data))
print("\nDiabetes label counts:")
print(diabetes_counts)

# Check for images without matching clinical records.
unmatched_images = image_names - set(clinical_data["image_name"])
print("\nImages without clinical records:", len(unmatched_images))

# Display all the column names in our clinical dataset.
print("\nClinical data columns:")
print(clinical_data.columns.tolist())

# Display how many image filenames are repeated.
print("\nDuplicate image names:")
print(clinical_data["image_name"].duplicated().sum())


# Check how many unique filename prefixes exist.
image_prefixes = clinical_data["image_name"].str.split("_").str[0]

print("\nUnique filename prefixes:", image_prefixes.nunique())
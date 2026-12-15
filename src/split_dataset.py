
from pathlib import Path
from sklearn.model_selection import train_test_split
import shutil

# Dataset paths
SOURCE_DIR = Path("dataset/animals")
OUTPUT_DIR = Path("dataset/split")

# Supported image formats
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# Collect image paths and their labels
image_paths = []
labels = []

for animal_folder in sorted(SOURCE_DIR.iterdir()):
    if animal_folder.is_dir():

        for image_path in animal_folder.iterdir():
            if image_path.suffix.lower() in IMAGE_EXTENSIONS:
                image_paths.append(image_path)
                labels.append(animal_folder.name)

# First split: 70% training, 30% temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    image_paths,
    labels,
    test_size=0.30,
    random_state=42,
    stratify=labels
)

# Second split: 15% validation, 15% testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# Organize the images into folders
splits = {
    "train": (X_train, y_train),
    "validation": (X_val, y_val),
    "test": (X_test, y_test)
}

for split_name, (paths, split_labels) in splits.items():

    for image_path, label in zip(paths, split_labels):

        destination = OUTPUT_DIR / split_name / label
        destination.mkdir(parents=True, exist_ok=True)

        shutil.copy2(
            image_path,
            destination / image_path.name
        )

    print(f"{split_name}: {len(paths):,} images")

print("\nDataset splitting completed.")

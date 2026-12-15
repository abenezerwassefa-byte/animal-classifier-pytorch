
from pathlib import Path
import matplotlib.pyplot as plt

DATASET_DIR = Path("dataset/animals")

# Count images in every animal category
class_counts = {}

for animal_folder in sorted(DATASET_DIR.iterdir()):
    if animal_folder.is_dir():

        image_count = sum(
            1 for file in animal_folder.iterdir()
            if file.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
        )

        class_counts[animal_folder.name] = image_count


# Dataset statistics
total_images = sum(class_counts.values())
total_classes = len(class_counts)

print("\nDATASET STATISTICS")
print("-" * 40)
print(f"Total images: {total_images:,}")
print(f"Total classes: {total_classes}")
print(f"Average images per class: {total_images / total_classes:.2f}")


# Class imbalance analysis
largest_class = max(class_counts, key=class_counts.get)
smallest_class = min(class_counts, key=class_counts.get)

largest_count = class_counts[largest_class]
smallest_count = class_counts[smallest_class]

imbalance_ratio = largest_count / smallest_count

print("\nCLASS IMBALANCE ANALYSIS")
print("-" * 40)
print(f"Largest class: {largest_class} ({largest_count})")
print(f"Smallest class: {smallest_class} ({smallest_count})")
print(f"Imbalance ratio: {imbalance_ratio:.2f}:1")

print("\nCLASSES WITH FEWER THAN 100 IMAGES")

for animal, count in class_counts.items():
    if count < 100:
        print(f"{animal}: {count}")


# Visualization
plt.figure(figsize=(16, 8))

plt.bar(class_counts.keys(), class_counts.values())

plt.title("Animal Dataset - Class Distribution")
plt.xlabel("Animal Categories")
plt.ylabel("Number of Images")

plt.xticks(rotation=90)
plt.tight_layout()
plt.show()


import tensorflow as tf
import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURATION
# ==========================================

DATASET_DIR = "dataset/split"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

AUTOTUNE = tf.data.AUTOTUNE


# ==========================================
# 2. LOAD TRAINING DATA
# ==========================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    f"{DATASET_DIR}/train",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=SEED
)

# Get class names from training directory
class_names = train_ds.class_names

print("\nANIMAL CLASSES")
print(class_names)
print(f"\nTotal classes: {len(class_names)}")


# ==========================================
# 3. LOAD VALIDATION DATA
# ==========================================

val_ds = tf.keras.utils.image_dataset_from_directory(
    f"{DATASET_DIR}/validation",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    class_names=class_names,
    shuffle=False
)


# ==========================================
# 4. LOAD TEST DATA
# ==========================================

test_ds = tf.keras.utils.image_dataset_from_directory(
    f"{DATASET_DIR}/test",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    class_names=class_names,
    shuffle=False
)


# ==========================================
# 5. OPTIMIZE THE DATA PIPELINE
# ==========================================

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
])

train_ds = train_ds.map(
    lambda images, labels: (data_augmentation(images, training=True), labels),
    num_parallel_calls=AUTOTUNE
)

train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)


# ==========================================
# 6. INSPECT A BATCH
# ==========================================

images, labels = next(iter(train_ds))

print("\nBATCH INSPECTION")
print("------------------------------")
print("Image batch shape:", images.shape)
print("Label batch shape:", labels.shape)
print("Image data type:", images.dtype)
print("Pixel value range:",
      float(tf.reduce_min(images)),
      "to",
      float(tf.reduce_max(images)))


# ==========================================
# 7. VISUALIZE SAMPLE IMAGES
# ==========================================

plt.figure(figsize=(12, 8))

for i in range(12):
    ax = plt.subplot(3, 4, i + 1)

    plt.imshow(images[i].numpy().astype("uint8"))

    label_index = int(labels[i])
    animal_name = class_names[label_index]

    plt.title(animal_name)
    plt.axis("off")

plt.tight_layout()
plt.show()


print("\nIMAGE LOADING COMPLETED.")

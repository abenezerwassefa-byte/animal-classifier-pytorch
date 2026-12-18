
import json
from pathlib import Path

import tensorflow as tf

from src.data_loader import load_datasets
from src.model import build_model


# -------------------------
# Configuration
# -------------------------

EPOCHS = 30
LEARNING_RATE = 0.001

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# -------------------------
# Load datasets
# -------------------------

print("Loading datasets...")

train_ds, val_ds, test_ds, class_names = load_datasets()

num_classes = len(class_names)

print(f"\nNumber of classes: {num_classes}")
print(f"Classes: {class_names}")

print("\nAvailable GPU devices:")
print(tf.config.list_physical_devices("GPU"))


# -------------------------
# Build and compile model
# -------------------------

print("\nBuilding model...")

model = build_model(num_classes=num_classes)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# -------------------------
# Training callbacks
# -------------------------

callbacks = [

    # Save the model whenever validation loss improves.
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_DIR / "best_model.keras"),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    # Stop training if validation loss stops improving.
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),

    # Reduce learning rate when validation loss plateaus.
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=1e-6,
        verbose=1
    )
]


# -------------------------
# Train model
# -------------------------

print("\nStarting training...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)


# -------------------------
# Save training history
# -------------------------

history_path = MODEL_DIR / "training_history.json"

with open(history_path, "w") as file:
    json.dump(history.history, file)

print("\nTraining complete.")
print(f"Best model saved to: {MODEL_DIR / 'best_model.keras'}")
print(f"Training history saved to: {history_path}")

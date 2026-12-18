
import tensorflow as tf


def build_model(num_classes):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(224, 224, 3)),

        # Normalize pixel values from 0–255 to 0–1
        tf.keras.layers.Rescaling(1./255),

        # Convolutional block 1
        tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),

        # Convolutional block 2
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),

        # Convolutional block 3
        tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),

        # Convolutional block 4
        tf.keras.layers.Conv2D(256, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),

        # Classification layers
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(num_classes, activation="softmax")
    ])

    return model

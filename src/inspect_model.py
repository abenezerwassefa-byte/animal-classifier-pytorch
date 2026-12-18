
from model import build_model

NUM_CLASSES = 64

model = build_model(NUM_CLASSES)

# Display the architecture
model.summary()

# Configure the model for training
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nMODEL COMPILATION SUCCESSFUL.")

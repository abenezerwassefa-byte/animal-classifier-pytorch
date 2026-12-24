# Animal Classifier

A multi-class image classification project that uses a custom Convolutional Neural Network (CNN) built with TensorFlow and Keras to classify animal images into 64 categories.

The project covers dataset inspection, preprocessing, data augmentation, model construction, and supervised training.

**Status:** Model training pipeline implemented. Independent test evaluation and inference workflow are not yet implemented.

## Overview

The objective of this project is to build an image classification model that learns to identify animal categories from labeled images.

The model uses a custom CNN architecture consisting of convolutional layers, max-pooling operations, global average pooling, and fully connected classification layers.

This is an experimental learning project focused on understanding and implementing a basic end-to-end image classification workflow.

## Dataset

The dataset contains images organized into 64 animal categories.

The dataset is expected to follow a directory-based structure, with one folder per animal category.

### Dataset split

The dataset was divided into three subsets using stratified sampling:

| Split | Images | Percentage |
|---|---:|---:|
| Training | 10,063 | 70% |
| Validation | 2,157 | 15% |
| Testing | 2,157 | 15% |
| **Total** | **14,377** | **100%** |

Stratification is used to preserve class proportions across the three subsets.

### Expected directory structure

The project expects the following structure:

```text
dataset/
├── animals/
│   ├── animal_class_1/
│   ├── animal_class_2/
│   └── ...
│
└── split/
    ├── train/
    │   ├── animal_class_1/
    │   ├── animal_class_2/
    │   └── ...
    │
    ├── validation/
    │   ├── animal_class_1/
    │   ├── animal_class_2/
    │   └── ...
    │
    └── test/
        ├── animal_class_1/
        ├── animal_class_2/
        └── ...
```

The dataset itself is not included in this repository.

## Model Architecture

The classifier is a custom sequential CNN implemented using TensorFlow/Keras.

Its architecture consists of:

1. Input layer accepting RGB images of size 224 × 224.
2. Pixel normalization using a rescaling layer.
3. Four convolutional blocks with 32, 64, 128, and 256 filters.
4. Max-pooling layers for spatial downsampling.
5. Global average pooling.
6. A fully connected layer with 256 units and ReLU activation.
7. Dropout with a rate of 0.5.
8. A 64-unit softmax output layer for classification.

The model uses sparse categorical cross-entropy as its loss function and Adam as its optimizer.

## Data Preprocessing and Augmentation

Images are loaded using `image_dataset_from_directory`.

The data loader:

- Resizes images to 224 × 224 pixels.
- Uses batches of 32 images.
- Converts labels to integer class indices.
- Uses a fixed seed of 42 for the training dataset shuffle.
- Applies augmentation to training images only.

The augmentation pipeline includes:

- Random horizontal flipping.
- Random rotation.
- Random zoom.

Validation and test datasets are not augmented.

Dataset loading uses TensorFlow's `tf.data` pipeline with prefetching to improve input-processing efficiency.

## Training Configuration

The current training configuration includes:

| Parameter | Value |
|---|---|
| Framework | TensorFlow / Keras |
| Image dimensions | 224 × 224 × 3 |
| Batch size | 32 |
| Maximum epochs | 30 |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Loss function | Sparse categorical cross-entropy |
| Primary metric | Accuracy |

### Training callbacks

Three callbacks are configured:

- **ModelCheckpoint:** Saves the model when validation loss improves.
- **EarlyStopping:** Stops training when validation loss stops improving for five epochs and restores the best weights.
- **ReduceLROnPlateau:** Reduces the learning rate when validation loss plateaus.

The training script saves:

```text
models/
├── best_model.keras
└── training_history.json
```

These outputs are generated during training and are not included in the repository.

## Project Structure

```text
animal-classifier/
│
├── src/
│   ├── data_loader.py
│   ├── environment_check.py
│   ├── inspect_model.py
│   ├── model.py
│   ├── split_dataset.py
│   └── train.py
│
├── requirements.txt
└── .gitignore
```

### Source files

| File | Responsibility |
|---|---|
| `data_loader.py` | Loads datasets, applies augmentation, and inspects image batches. |
| `environment_check.py` | Examines dataset class distribution and class imbalance. |
| `inspect_model.py` | Displays and compiles the model architecture. |
| `model.py` | Defines the CNN architecture. |
| `split_dataset.py` | Creates stratified training, validation, and test splits. |
| `train.py` | Configures and trains the model, saves the best checkpoint and training history. |

## Installation

Clone the repository:

```bash
git clone https://github.com/abenezerwassefa-byte/animal-classifier.git
cd animal-classifier
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

The required packages are:

- TensorFlow
- NumPy
- Matplotlib
- Scikit-learn
- Pillow

## Usage

### 1. Prepare the dataset

Place the original dataset inside `dataset/animals/`, with one directory per animal category.

### 2. Inspect the dataset

```bash
python src/environment_check.py
```

This script reports the number of images per category and calculates a class imbalance ratio.

### 3. Create dataset splits

```bash
python src/split_dataset.py
```

This creates the training, validation, and testing directory structure under `dataset/split/`.

### 4. Inspect the loaded data

```bash
python -m src.data_loader
```

This loads the datasets, displays class names, and visualizes a batch of training images.

### 5. Train the model

```bash
python -m src.train
```

The training script builds the CNN, trains it using the training dataset, monitors validation loss, and saves the best checkpoint and training history.

## Current Limitations

The project is still under development.

The current implementation does not yet include:

- Independent evaluation of the final model on the test dataset.
- Precision, recall, F1-score, or confusion matrix reporting.
- A dedicated image inference script.
- A user-facing application or API.
- A documented dataset source and licensing information.
- Fully pinned dependency versions.

Although the test dataset is loaded by the training pipeline, it is not currently passed to a separate evaluation procedure.

No final test performance is claimed in this repository.

## Future Work

Planned improvements include:

- Implementing independent test-set evaluation.
- Adding per-class performance metrics and a confusion matrix.
- Investigating model errors and class imbalance.
- Developing a standalone inference script.
- Improving experiment reproducibility.
- Comparing architectural and training configurations.

## Technologies

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Scikit-learn
- Pillow

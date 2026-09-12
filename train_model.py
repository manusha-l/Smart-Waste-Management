"""
Smart Waste Classification System - Model Training Script
----------------------------------------------------------
This script trains a deep learning image classification model using transfer
learning with MobileNetV2 (a lightweight, fast pretrained CNN from Google).

It expects the dataset to be organized in folders, one folder per class:

    dataset/
        train/
            plastic/
            paper/
            glass/
            metal/
            organic/
            cardboard/
            e_waste/
        validation/
            plastic/
            paper/
            ...

Each subfolder should contain images of that waste category. The script
automatically detects class names from the folder names.

If no separate validation/ directory exists, a portion of the training data
is automatically held out for validation.

After training, the model is saved to model/waste_model.keras and the class
names are saved to model/class_names.json so the Flask app can load them.

Usage:
    python train_model.py

Before running, make sure you have your dataset placed in dataset/train/
with one subfolder per waste category containing images.
"""

import os
import json
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "validation")

MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "waste_model.keras")
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.json")

# Image dimensions — must match the preprocessing in app.py.
IMG_SIZE = (224, 224)
IMG_SHAPE = IMG_SIZE + (3,)  # (224, 224, 3)

BATCH_SIZE = 32
EPOCHS = 15
INITIAL_LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2  # Used only if no validation/ directory exists.

# Random seed for reproducibility.
SEED = 42


# --------------------------------------------------------------------------- #
# Step 1: Discover dataset and class names
# --------------------------------------------------------------------------- #

def get_class_names():
    """Scan the training directory and return sorted class names."""
    if not os.path.isdir(TRAIN_DIR):
        print(f"[ERROR] Training directory not found: {TRAIN_DIR}")
        print("[INFO] Please create the dataset folder structure and add images.")
        print("[INFO] Expected structure:")
        print("  dataset/train/<class_name>/image1.jpg")
        print("  dataset/train/<class_name>/image2.jpg")
        return None

    class_names = sorted([
        d for d in os.listdir(TRAIN_DIR)
        if os.path.isdir(os.path.join(TRAIN_DIR, d))
    ])

    if len(class_names) == 0:
        print(f"[ERROR] No class subfolders found in {TRAIN_DIR}")
        print("[INFO] Create one subfolder per waste category and add images inside.")
        return None

    print(f"[INFO] Found {len(class_names)} classes: {class_names}")
    return class_names


# --------------------------------------------------------------------------- #
# Step 2: Create data pipelines with augmentation
# --------------------------------------------------------------------------- #

def create_data_pipeline(class_names):
    """
    Create training and validation tf.data.Dataset pipelines.
    Uses data augmentation for training to improve generalization.
    """
    # Data augmentation layer — applied only during training.
    data_augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.15),
        layers.RandomContrast(0.10),
    ], name="data_augmentation")

    has_val_dir = os.path.isdir(VAL_DIR) and any(
        os.path.isdir(os.path.join(VAL_DIR, d)) for d in os.listdir(VAL_DIR)
    )

    if has_val_dir:
        print("[INFO] Using separate validation directory.")
        train_ds = tf.keras.utils.image_dataset_from_directory(
            TRAIN_DIR,
            shuffle=True,
            seed=SEED,
            image_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            label_mode="int",
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            VAL_DIR,
            shuffle=False,
            image_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            label_mode="int",
        )
    else:
        print(f"[INFO] No validation directory found. Splitting {int((1-VALIDATION_SPLIT)*100)}% train / {int(VALIDATION_SPLIT*100)}% validation.")
        train_ds = tf.keras.utils.image_dataset_from_directory(
            TRAIN_DIR,
            validation_split=VALIDATION_SPLIT,
            subset="training",
            shuffle=True,
            seed=SEED,
            image_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            label_mode="int",
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            TRAIN_DIR,
            validation_split=VALIDATION_SPLIT,
            subset="validation",
            shuffle=False,
            seed=SEED,
            image_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            label_mode="int",
        )

    # Cache and prefetch for performance.
    AUTOTUNE = tf.data.AUTOTUNE

    # Apply augmentation to training data only.
    train_ds = train_ds.map(
        lambda x, y: (data_augmentation(x, training=True), y),
        num_parallel_calls=AUTOTUNE,
    )

    # Apply MobileNetV2 preprocessing to both datasets.
    train_ds = train_ds.map(
        lambda x, y: (preprocess_input(tf.cast(x, tf.float32)), y),
        num_parallel_calls=AUTOTUNE,
    )
    val_ds = val_ds.map(
        lambda x, y: (preprocess_input(tf.cast(x, tf.float32)), y),
        num_parallel_calls=AUTOTUNE,
    )

    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds


# --------------------------------------------------------------------------- #
# Step 3: Build the transfer-learning model
# --------------------------------------------------------------------------- #

def build_model(num_classes):
    """
    Build a transfer-learning model on top of MobileNetV2.
    The base model is frozen initially (feature extraction).
    """
    # Load the pretrained MobileNetV2 without its top classification layer.
    base_model = MobileNetV2(
        input_shape=IMG_SHAPE,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False  # Freeze base model weights.

    model = keras.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation="softmax"),
    ], name="waste_classifier")

    return model, base_model


# --------------------------------------------------------------------------- #
# Step 4: Train the model
# --------------------------------------------------------------------------- #

def train_model(model, train_ds, val_ds):
    """
    Train the model in two phases:
    1. Feature extraction (frozen base model).
    2. Fine-tuning (unfreeze top layers of the base model for a few epochs).
    """
    # --- Phase 1: Feature extraction --- #
    print("\n[INFO] Phase 1: Feature extraction training...")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=INITIAL_LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # Stop training early if validation accuracy stops improving.
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
    )

    # Reduce learning rate when validation loss plateaus.
    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-7,
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[early_stopping, reduce_lr],
    )

    # --- Phase 2: Fine-tuning --- #
    print("\n[INFO] Phase 2: Fine-tuning top layers of MobileNetV2...")
    base_model = model.layers[0]
    base_model.trainable = True

    # Freeze all but the last 30 layers of the base model.
    fine_tune_at = len(base_model.layers) - 30
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    # Recompile with a lower learning rate for fine-tuning.
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=INITIAL_LEARNING_RATE / 10),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    fine_tune_epochs = 10
    total_epochs = len(history.epoch) + fine_tune_epochs

    history_fine = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=total_epochs,
        initial_epoch=len(history.epoch),
        callbacks=[early_stopping, reduce_lr],
    )

    return history, history_fine


# --------------------------------------------------------------------------- #
# Step 5: Evaluate and save
# --------------------------------------------------------------------------- #

def evaluate_and_save(model, val_ds, class_names):
    """Evaluate the model on the validation set and save the model + class names."""
    print("\n[INFO] Evaluating model on validation data...")
    val_loss, val_accuracy = model.evaluate(val_ds, verbose=1)
    print(f"\n{'='*50}")
    print(f"  Validation Loss:     {val_loss:.4f}")
    print(f"  Validation Accuracy: {val_accuracy*100:.2f}%")
    print(f"{'='*50}\n")

    # Create model directory if it doesn't exist.
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Save the trained model.
    model.save(MODEL_PATH)
    print(f"[INFO] Model saved to: {MODEL_PATH}")

    # Save class names as JSON.
    with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)
    print(f"[INFO] Class names saved to: {CLASS_NAMES_PATH}")

    return val_accuracy


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #

def main():
    print("=" * 60)
    print("  Smart Waste Classification System - Model Training")
    print("=" * 60)

    # Suppress verbose TensorFlow logging.
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

    # Check for GPU.
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        print(f"[INFO] GPU detected: {len(gpus)} GPU(s) available.")
    else:
        print("[INFO] No GPU detected. Training will use CPU (this may be slower).")

    # Step 1: Discover classes.
    class_names = get_class_names()
    if class_names is None:
        return

    # Step 2: Create data pipelines.
    print("\n[INFO] Loading and preprocessing images...")
    train_ds, val_ds = create_data_pipeline(class_names)

    # Step 3: Build the model.
    print("\n[INFO] Building transfer-learning model with MobileNetV2...")
    model, base_model = build_model(num_classes=len(class_names))
    model.summary()

    # Step 4: Train.
    print("\n[INFO] Starting training...")
    history, history_fine = train_model(model, train_ds, val_ds)

    # Step 5: Evaluate and save.
    val_accuracy = evaluate_and_save(model, val_ds, class_names)

    print("[INFO] Training complete!")
    print(f"[INFO] Final validation accuracy: {val_accuracy*100:.2f}%")
    print("[INFO] You can now run 'python app.py' to start the web application.")


if __name__ == "__main__":
    main()

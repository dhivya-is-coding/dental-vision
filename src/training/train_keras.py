"""Training script for Keras models (Simple CNN and ResNet50 Transfer)."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.models.keras_cnn import build_simple_cnn
from src.models.keras_transfer import build_keras_resnet50

TRAIN_DIR = Path("data/train")
VAL_DIR = Path("data/val")
RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")

IMAGE_SIZE = (224, 224)
SEED = 42


def create_augmentation_layer():
    """Create data augmentation pipeline for training."""
    return keras.Sequential([
        keras.layers.RandomFlip("horizontal"),
        keras.layers.RandomRotation(0.04),  # ~15 degrees
        keras.layers.RandomBrightness(0.1),
        keras.layers.RandomContrast(0.1),
    ])


def load_dataset(directory, batch_size, shuffle=True):
    """Load dataset from directory."""
    ds = keras.utils.image_dataset_from_directory(
        directory,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        label_mode='binary',
        class_names=['acceptable', 'needs_review'],
        shuffle=shuffle,
        seed=SEED,
    )
    return ds


def get_class_weights(train_dir):
    """Compute class weights from training set distribution."""
    acceptable = len(list((train_dir / "acceptable").glob("*")))
    needs_review = len(list((train_dir / "needs_review").glob("*")))
    total = acceptable + needs_review
    weights = {
        0: total / (2 * acceptable),
        1: total / (2 * needs_review),
    }
    print(f"Class weights: acceptable={weights[0]:.3f}, needs_review={weights[1]:.3f}")
    return weights


def train(model_type, epochs, batch_size, learning_rate):
    """Train a Keras model."""
    tf.random.set_seed(SEED)
    np.random.seed(SEED)

    RESULTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    # Build model
    if model_type == "cnn":
        model = build_simple_cnn()
        model_name = "keras_cnn"
    elif model_type == "resnet50":
        model = build_keras_resnet50()
        model_name = "keras_resnet50"
    else:
        print(f"Unknown model type: {model_type}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")

    # Load data
    print("\nLoading data...")
    train_ds = load_dataset(TRAIN_DIR, batch_size)
    val_ds = load_dataset(VAL_DIR, batch_size, shuffle=False)

    # Pipeline: augment (on [0,255]) -> scale to [0,1] -> ImageNet normalize
    augmentation = create_augmentation_layer()

    def preprocess_train(images, labels):
        images = tf.cast(images, tf.float32)
        images = augmentation(images, training=True)
        images = images / 255.0
        # ImageNet normalization
        mean = tf.constant([0.485, 0.456, 0.406], shape=[1, 1, 1, 3])
        std = tf.constant([0.229, 0.224, 0.225], shape=[1, 1, 1, 3])
        images = (images - mean) / std
        return images, labels

    def preprocess_val(images, labels):
        images = tf.cast(images, tf.float32) / 255.0
        mean = tf.constant([0.485, 0.456, 0.406], shape=[1, 1, 1, 3])
        std = tf.constant([0.229, 0.224, 0.225], shape=[1, 1, 1, 3])
        images = (images - mean) / std
        return images, labels

    train_ds = train_ds.map(preprocess_train, num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = val_ds.map(preprocess_val, num_parallel_calls=tf.data.AUTOTUNE)

    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

    # Class weights
    class_weights = get_class_weights(TRAIN_DIR)

    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=['accuracy'],
    )

    # Callbacks
    model_path = MODELS_DIR / f"{model_name}.keras"
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            str(model_path),
            monitor='val_loss',
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    # Train
    print(f"\nTraining for up to {epochs} epochs...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    # Save training history
    history_path = RESULTS_DIR / f"history_{model_name}.json"
    history_data = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with open(history_path, 'w') as f:
        json.dump(history_data, f, indent=2)
    print(f"Training history saved to {history_path}")

    # Final metrics
    best_epoch = np.argmin(history.history['val_loss']) + 1
    best_val_loss = min(history.history['val_loss'])
    best_val_acc = history.history['val_accuracy'][best_epoch - 1]
    print(f"\nBest epoch: {best_epoch}")
    print(f"  Val loss: {best_val_loss:.4f}")
    print(f"  Val acc:  {best_val_acc:.4f}")
    print(f"\nModel saved to {model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Keras dental classifier")
    parser.add_argument("--model", type=str, required=True, choices=["cnn", "resnet50"],
                        help="Model type: cnn or resnet50")
    parser.add_argument("--epochs", type=int, default=30, help="Max training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    args = parser.parse_args()

    train(args.model, args.epochs, args.batch_size, args.lr)

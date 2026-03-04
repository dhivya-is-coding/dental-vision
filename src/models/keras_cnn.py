"""Simple CNN baseline model using Keras."""

import tensorflow as tf
from tensorflow import keras


def build_simple_cnn(input_shape=(224, 224, 3)):
    """Build a simple 3-layer CNN for binary classification."""
    model = keras.Sequential([
        keras.layers.Conv2D(32, 3, activation='relu', input_shape=input_shape),
        keras.layers.MaxPooling2D(),
        keras.layers.Conv2D(64, 3, activation='relu'),
        keras.layers.MaxPooling2D(),
        keras.layers.Conv2D(128, 3, activation='relu'),
        keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(1, activation='sigmoid'),
    ])
    return model


if __name__ == "__main__":
    model = build_simple_cnn()
    model.summary()

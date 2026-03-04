"""Keras ResNet50 transfer learning model."""

import tensorflow as tf
from tensorflow import keras


def build_keras_resnet50(input_shape=(224, 224, 3)):
    """Build ResNet50 transfer learning model for binary classification."""
    base_model = keras.applications.ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape,
    )
    base_model.trainable = False

    inputs = keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.3)(x)
    outputs = keras.layers.Dense(1, activation='sigmoid')(x)

    model = keras.Model(inputs, outputs)
    return model


if __name__ == "__main__":
    model = build_keras_resnet50()
    model.summary()

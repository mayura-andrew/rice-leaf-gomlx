"""Keras definition of ``rice_cnn_v2``, a 1-to-1 mirror of ``go/internal/model/cnn.go``.

Layer names map to GoMLX scopes (``conv1``..``conv4``, ``bn1``..``bn4``,
``dense1``, ``logits``) and are part of the saved ``.keras`` format: do not
rename them.
"""

from __future__ import annotations

import tensorflow as tf

from rice_leaf.config import (
    BN_EPSILON,
    BN_MOMENTUM,
    CHANNELS,
    CONV_FILTERS,
    DENSE_UNITS,
    DROPOUT_RATE,
    IMG_SIZE,
    KERNEL_SIZE,
    NUM_CLASSES,
    SEED,
)


def set_seeds(seed: int = SEED) -> None:
    """Seed Python, NumPy and TensorFlow RNGs for reproducible runs."""
    tf.keras.utils.set_random_seed(seed)


def build_rice_cnn_v2(num_classes: int = NUM_CLASSES, img_size: int = IMG_SIZE) -> tf.keras.Model:
    """Build the 4-block CNN that outputs raw logits.

    ``4 x [Conv2D(3x3, same) -> BatchNorm -> ReLU -> MaxPool(2)]`` with 16/32/64/128
    filters, then ``GlobalAvgPool -> Dense(64, ReLU) -> Dropout(0.3) -> Dense(num_classes)``.
    With 10 classes: 106,826 trainable + 480 non-trainable parameters.
    """
    inputs = tf.keras.Input(shape=(img_size, img_size, CHANNELS), name="leaf_image")
    x = inputs

    for idx, filters in enumerate(CONV_FILTERS, start=1):
        x = tf.keras.layers.Conv2D(
            filters=filters,
            kernel_size=KERNEL_SIZE,
            padding="same",
            use_bias=True,
            kernel_initializer="he_normal",
            name=f"conv{idx}",
        )(x)
        x = tf.keras.layers.BatchNormalization(
            momentum=BN_MOMENTUM, epsilon=BN_EPSILON, name=f"bn{idx}"
        )(x)
        x = tf.keras.layers.ReLU(name=f"relu{idx}")(x)
        x = tf.keras.layers.MaxPooling2D(pool_size=2, strides=2, name=f"pool{idx}")(x)

    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dense(
        DENSE_UNITS, activation="relu", kernel_initializer="he_normal", name="dense1"
    )(x)
    x = tf.keras.layers.Dropout(DROPOUT_RATE, name="dropout1")(x)
    # Raw logits, paired with SparseCategoricalCrossentropy(from_logits=True)
    # to match GoMLX scratch.SparseCrossEntropyLogits.
    logits = tf.keras.layers.Dense(num_classes, name="logits")(x)

    return tf.keras.Model(inputs=inputs, outputs=logits, name="rice_cnn_v2_keras")


def compile_model(model: tf.keras.Model, learning_rate: float) -> tf.keras.Model:
    """Compile with Adam and sparse categorical cross-entropy on logits."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    return model


def count_params(model: tf.keras.Model) -> tuple[int, int]:
    """Return ``(trainable, non_trainable)`` parameter counts."""
    trainable = sum(int(tf.size(w)) for w in model.trainable_weights)
    non_trainable = sum(int(tf.size(w)) for w in model.non_trainable_weights)
    return trainable, non_trainable

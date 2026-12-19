"""Keras definition of the rice leaf CNN, a 1-to-1 mirror of ``go/internal/model/cnn.go``.

``norm="batch"`` builds ``rice_cnn_v2``; ``"layer"`` and ``"rms"`` build the v3
ablation variants with batch-independent normalization.

Layer names map to GoMLX scopes (``conv1``..``conv4``, ``bn1``..``bn4`` /
``ln1``..``ln4`` / ``rms1``..``rms4``, ``dense1``, ``logits``) and are part of
the saved ``.keras`` format: do not rename them.
"""

from __future__ import annotations

from os import PathLike
from typing import Any

import tensorflow as tf

from rice_leaf.config import (
    BN_EPSILON,
    BN_MOMENTUM,
    CHANNELS,
    CONV_FILTERS,
    DEFAULT_NORM,
    DENSE_UNITS,
    DROPOUT_RATE,
    IMG_SIZE,
    KERNEL_SIZE,
    NORM_EPSILON,
    NORMS,
    NUM_CLASSES,
    SEED,
)

# Scope/layer-name prefix per normalization, shared with GoMLX.
NORM_PREFIX = {"batch": "bn", "layer": "ln", "rms": "rms"}


@tf.keras.utils.register_keras_serializable(package="rice_leaf")
class RMSNorm2D(tf.keras.layers.Layer):
    """Channel-last RMSNorm matching GoMLX ``scratch.RMSNorm2D``.

    ``y = gamma * x / sqrt(mean_c(x^2) + eps)`` per image and spatial position,
    with a trainable per-channel ``gamma`` and no shift. Registered as
    serializable so saved ``.keras`` models reload without ``custom_objects``.
    """

    def __init__(self, epsilon: float = NORM_EPSILON, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.epsilon = epsilon

    def build(self, input_shape: tf.TensorShape) -> None:
        self.gamma = self.add_weight(
            name="gamma", shape=(int(input_shape[-1]),), initializer="ones", trainable=True
        )

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        mean_sq = tf.reduce_mean(tf.square(inputs), axis=-1, keepdims=True)
        return inputs * tf.math.rsqrt(mean_sq + self.epsilon) * self.gamma

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "epsilon": self.epsilon}


def norm_layer(norm: str, idx: int) -> tf.keras.layers.Layer:
    """Normalization layer for conv block ``idx`` (1-based)."""
    name = f"{NORM_PREFIX.get(norm, norm)}{idx}"
    if norm == "batch":
        return tf.keras.layers.BatchNormalization(
            momentum=BN_MOMENTUM, epsilon=BN_EPSILON, name=name
        )
    if norm == "layer":
        return tf.keras.layers.LayerNormalization(axis=-1, epsilon=NORM_EPSILON, name=name)
    if norm == "rms":
        return RMSNorm2D(epsilon=NORM_EPSILON, name=name)
    raise ValueError(f"unsupported norm {norm!r}; want one of {', '.join(NORMS)}")


def set_seeds(seed: int = SEED) -> None:
    """Seed Python, NumPy and TensorFlow RNGs for reproducible runs."""
    tf.keras.utils.set_random_seed(seed)


def build_rice_cnn_v2(
    num_classes: int = NUM_CLASSES, img_size: int = IMG_SIZE, norm: str = DEFAULT_NORM
) -> tf.keras.Model:
    """Build the 4-block CNN that outputs raw logits.

    ``4 x [Conv2D(3x3, same) -> Norm -> ReLU -> MaxPool(2)]`` with 16/32/64/128
    filters, then ``GlobalAvgPool -> Dense(64, ReLU) -> Dropout(0.3) -> Dense(num_classes)``.
    With 10 classes (trainable + non-trainable): batch 106,826 + 480,
    layer 106,826 + 0, rms 106,586 + 0.
    """
    if norm not in NORMS:
        raise ValueError(f"unsupported norm {norm!r}; want one of {', '.join(NORMS)}")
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
        x = norm_layer(norm, idx)(x)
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

    name = "rice_cnn_v2_keras" if norm == "batch" else f"rice_cnn_v3_{norm}_keras"
    return tf.keras.Model(inputs=inputs, outputs=logits, name=name)


def load_saved_model(path: str | PathLike[str]) -> tf.keras.Model:
    """Load a saved ``.keras`` model of any norm variant.

    Importing this module registers :class:`RMSNorm2D`, which v3 ``rms``
    models need to deserialize.
    """
    return tf.keras.models.load_model(path)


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

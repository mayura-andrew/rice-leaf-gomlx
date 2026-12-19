"""Architecture parity with GoMLX go/internal/model/cnn.go (see cnn_test.go)."""

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from rice_leaf.config import (  # noqa: E402
    EXPECTED_NON_TRAINABLE_PARAMS,
    EXPECTED_TRAINABLE_PARAMS,
    IMG_SIZE,
    NUM_CLASSES,
)
from rice_leaf.model import build_rice_cnn_v2, compile_model, count_params, set_seeds  # noqa: E402


@pytest.fixture(scope="module")
def model():
    set_seeds(42)
    return build_rice_cnn_v2()


def test_output_shape(model):
    x = np.zeros((2, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    y = model(x, training=False)
    assert tuple(y.shape) == (2, NUM_CLASSES)
    assert np.all(np.isfinite(y.numpy()))


def test_parameter_counts(model):
    trainable, non_trainable = count_params(model)
    assert trainable == EXPECTED_TRAINABLE_PARAMS == 106_826
    assert non_trainable == EXPECTED_NON_TRAINABLE_PARAMS == 480


def test_layer_names_match_gomlx_scopes(model):
    # Saved .keras files and the Go checkpoint share these names; renaming
    # breaks loading checkpoints/keras_cnn_v2.keras.
    weighted = [layer.name for layer in model.layers if layer.weights]
    assert weighted == [
        "conv1",
        "bn1",
        "conv2",
        "bn2",
        "conv3",
        "bn3",
        "conv4",
        "bn4",
        "dense1",
        "logits",
    ]


def test_layer_shapes_match_gomlx(model):
    # GoMLX: conv kernel [3,3,in,out], dense weights [in,out].
    assert tuple(model.get_layer("conv1").kernel.shape) == (3, 3, 3, 16)
    assert tuple(model.get_layer("conv4").kernel.shape) == (3, 3, 64, 128)
    assert tuple(model.get_layer("dense1").kernel.shape) == (128, 64)
    assert tuple(model.get_layer("logits").kernel.shape) == (64, 10)
    bn = model.get_layer("bn1")
    assert bn.momentum == pytest.approx(0.9)
    assert bn.epsilon == pytest.approx(1e-5)


def test_outputs_raw_logits_and_compiles(model):
    compile_model(model, 1e-3)
    assert model.loss.get_config()["from_logits"] is True
    assert model.layers[-1].get_config()["activation"] == "linear"


def test_seeding_is_deterministic():
    set_seeds(123)
    a = build_rice_cnn_v2().get_layer("conv1").kernel.numpy()
    set_seeds(123)
    b = build_rice_cnn_v2().get_layer("conv1").kernel.numpy()
    np.testing.assert_array_equal(a, b)

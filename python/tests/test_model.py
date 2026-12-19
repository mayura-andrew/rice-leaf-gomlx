"""Architecture parity with GoMLX go/internal/model/cnn.go (see cnn_test.go)."""

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from rice_leaf.config import (  # noqa: E402
    EXPECTED_NON_TRAINABLE_PARAMS,
    EXPECTED_PARAMS,
    EXPECTED_TRAINABLE_PARAMS,
    IMG_SIZE,
    NUM_CLASSES,
)
from rice_leaf.model import (  # noqa: E402
    RMSNorm2D,
    build_rice_cnn_v2,
    compile_model,
    count_params,
    load_saved_model,
    set_seeds,
)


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


# --- v3 normalization ablation (mirrors Go TestRiceLeafCNNShapeAndParams) ---


@pytest.mark.parametrize("norm", ["batch", "layer", "rms"])
def test_norm_variant_params_match_gomlx(norm):
    model = build_rice_cnn_v2(norm=norm)
    assert count_params(model) == EXPECTED_PARAMS[norm]
    prefix = {"batch": "bn", "layer": "ln", "rms": "rms"}[norm]
    weighted = [layer.name for layer in model.layers if layer.weights]
    assert weighted[1::2][:4] == [f"{prefix}{i}" for i in range(1, 5)]


def test_layer_norm_settings():
    ln = build_rice_cnn_v2(norm="layer").get_layer("ln1")
    assert ln.epsilon == pytest.approx(1e-5)
    assert list(ln.axis) == [3]  # channel-last
    assert tuple(ln.gamma.shape) == tuple(ln.beta.shape) == (16,)


def test_rms_norm_formula():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 3, 3, 4)).astype(np.float32)
    layer = RMSNorm2D()
    y = layer(x).numpy()
    want = x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-5)
    np.testing.assert_allclose(y, want, rtol=1e-5, atol=1e-6)
    assert [w.name for w in layer.weights] == ["gamma"]


def test_unknown_norm_rejected():
    with pytest.raises(ValueError, match="unsupported norm"):
        build_rice_cnn_v2(norm="group")


@pytest.mark.parametrize("norm", ["layer", "rms"])
def test_v3_model_save_and_reload(tmp_path, norm):
    set_seeds(7)
    model = build_rice_cnn_v2(norm=norm)
    path = tmp_path / f"m_{norm}.keras"
    model.save(path)
    reloaded = load_saved_model(path)
    x = np.random.default_rng(1).random((2, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    np.testing.assert_allclose(
        model(x, training=False).numpy(), reloaded(x, training=False).numpy(), atol=1e-6
    )
    assert reloaded.name == f"rice_cnn_v3_{norm}_keras"

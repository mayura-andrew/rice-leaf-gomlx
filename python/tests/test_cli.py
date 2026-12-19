"""CLI argument handling (no training)."""

import pytest

from rice_leaf.cli import build_parser, main, resolve_config


def test_defaults_match_previous_script():
    args = build_parser().parse_args([])
    assert (args.epochs, args.batch_size, args.lr, args.seed) == (15, 32, 1e-3, 42)
    assert args.norm == "batch"
    cfg = resolve_config(args)
    assert str(cfg.model_out) == "checkpoints/keras_cnn_v2.keras"
    assert str(cfg.report_dir) == "report"
    assert str(cfg.splits_dir) == "data/splits"


@pytest.mark.parametrize("norm", ["layer", "rms"])
def test_v3_norms_default_to_separate_paths(norm):
    # The v2 model and report/*.csv must never be overwritten by an ablation run.
    cfg = resolve_config(build_parser().parse_args(["--norm", norm]))
    assert str(cfg.model_out) == f"checkpoints/keras_cnn_v3_{norm}.keras"
    assert str(cfg.report_dir) == f"report/v3_{norm}"


def test_explicit_paths_override_norm_defaults():
    args = build_parser().parse_args(
        ["--norm", "rms", "--model-out", "a.keras", "--report-dir", "r"]
    )
    cfg = resolve_config(args)
    assert (str(cfg.model_out), str(cfg.report_dir)) == ("a.keras", "r")


def test_rejects_unknown_norm():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--norm", "group"])


def test_predict_and_eval_only_are_exclusive():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--predict", "x.png", "--eval-only"])


def test_refuses_to_overwrite_existing_model(tmp_path, capsys):
    model = tmp_path / "m.keras"
    model.write_bytes(b"existing")
    assert main(["--model-out", str(model)]) == 1
    assert "--overwrite" in capsys.readouterr().err
    assert model.read_bytes() == b"existing"


def test_eval_only_requires_model(tmp_path, capsys):
    assert main(["--eval-only", "--model-out", str(tmp_path / "missing.keras")]) == 1
    assert "model not found" in capsys.readouterr().err


def test_rejects_invalid_hyperparameters(capsys):
    assert main(["--epochs", "0"]) == 2

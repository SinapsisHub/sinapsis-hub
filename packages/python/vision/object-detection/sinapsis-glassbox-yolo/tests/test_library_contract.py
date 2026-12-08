"""Exercise the actual public Glassbox YOLO API, without Sinapsis or downloads."""

import inspect
from pathlib import Path

import numpy as np
import pytest
from glassbox_yolo import GlassboxYOLO, InferenceConfig, SimplifiedConfig, TrainingResult
from glassbox_yolo.val import validate
from pydantic import ValidationError

from sinapsis_glassbox_yolo.helpers.training import TrainingConfig, train_detector
from sinapsis_glassbox_yolo.helpers.weights import (
    CheckpointRevision,
    checkpoint_from_upstream,
    validate_weight_source,
)


def test_config_reuses_upstream_schema() -> None:
    assert set(SimplifiedConfig.model_fields) == set(TrainingConfig.model_fields)
    config = TrainingConfig(data="dataset.yaml", pretrained="yolo11s", extra={"nc": 2})
    restored = SimplifiedConfig.model_validate(config.model_dump(mode="json"))
    assert restored.pretrained == "yolo11s" and restored.extra == {"nc": 2}
    assert restored.workers == 0 and not restored.export_onnx


@pytest.mark.parametrize(
    "options",
    [
        {"epochs": 0},
        {"imgsz": 63},
        {"extra": {"nc": 0}},
        {"extra": {"nc": True}},
        {"optimizer": "unknown"},
    ],
)
def test_training_validation(options: dict) -> None:
    with pytest.raises(ValidationError):
        TrainingConfig(data="data.yaml", **options)


def test_validation_api_contract() -> None:
    assert {"data", "batch", "imgsz", "device", "workers", "use_ema", "per_class"} <= set(
        inspect.signature(validate).parameters
    )
    assert "options" in inspect.signature(GlassboxYOLO.predict).parameters


@pytest.mark.parametrize("identifier", ["yolo11n", "yolo11s"])
def test_official_identifier_does_not_require_network(identifier: str) -> None:
    assert validate_weight_source(identifier) == identifier


def test_checkpoint_resolution_and_revision(checkpoint: str) -> None:
    first = CheckpointRevision.from_path(checkpoint)
    assert checkpoint_from_upstream({"best_model": checkpoint}, "Train") == checkpoint
    Path(checkpoint).write_bytes(b"new revision")
    assert CheckpointRevision.from_path(checkpoint) != first


@pytest.mark.parametrize(
    "value", [None, {}, {"best_model": None}, {"best_model": 3}, {"last_model": "last.pt"}]
)
def test_invalid_upstream_payload(value: object) -> None:
    with pytest.raises(ValueError, match="best_model"):
        checkpoint_from_upstream(value, "Train")


def test_missing_and_onnx_weights(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        validate_weight_source(str(tmp_path / "missing.pt"))
    onnx = tmp_path / "model.onnx"
    onnx.touch()
    with pytest.raises(ValueError, match="ONNX"):
        validate_weight_source(str(onnx))


@pytest.mark.integration
def test_real_training_validation_and_batched_prediction(
    tiny_dataset: Path, tmp_path: Path
) -> None:
    config = TrainingConfig(
        data=str(tiny_dataset),
        epochs=1,
        imgsz=64,
        batch_size=4,
        device="cpu",
        project=str(tmp_path / "runs"),
        name="tiny",
        seed=42,
        mosaic=0,
        extra={"nc": 2},
    )
    result = train_detector(config)
    assert isinstance(result, TrainingResult)
    assert (
        result.best_model is not None
        and result.best_model.is_file()
        and result.best_model.is_absolute()
    )
    detector = GlassboxYOLO.from_pretrained(result.best_model, device="cpu")
    images = [np.zeros((64, 64, 3), dtype=np.uint8), np.zeros((40, 80, 3), dtype=np.uint8)]
    predictions = detector.predict(
        images, options=InferenceConfig(imgsz=64, batch_size=2, conf=0.0, max_det=5)
    )
    assert [item.image_shape for item in predictions] == [(64, 64), (40, 80)]
    assert all(len(item.detections) <= 5 for item in predictions)
    metrics = validate(result.best_model, data=tiny_dataset, batch=4, workers=0, device="cpu")
    assert "mAP50-95" in metrics

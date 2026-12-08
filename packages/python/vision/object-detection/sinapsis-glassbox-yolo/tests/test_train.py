"""Training Template contract with the real Sinapsis framework."""

from pathlib import Path

import pytest
from glassbox_yolo import TrainingResult
from pydantic import ValidationError


from conftest import metadata
from sinapsis.data_transport import DataContainer

from sinapsis_glassbox_yolo.templates import glassbox_yolo_train as train_module
from sinapsis_glassbox_yolo.templates.glassbox_yolo_train import (
    GlassboxYOLOTrain,
    GlassboxYOLOTrainAttributes,
)


def make_template(data: Path, **options: object) -> GlassboxYOLOTrain:
    return GlassboxYOLOTrain(
        {"metadata": metadata("trainer"), "config": {"data": str(data), **options}}
    )


def test_training_config_requires_data() -> None:
    with pytest.raises(ValidationError):
        GlassboxYOLOTrainAttributes(config={})


def test_training_result_and_execute_once(
    monkeypatch: pytest.MonkeyPatch, tiny_dataset: Path, checkpoint: str
) -> None:
    calls = []

    def train(config):
        calls.append(config)
        return TrainingResult(epochs=1, best_model=Path(checkpoint), last_model=Path(checkpoint))

    monkeypatch.setattr(train_module, "train_detector", train)
    template = make_template(tiny_dataset, pretrained="yolo11s", extra={"nc": 2}, epochs=1)
    container = DataContainer()
    assert template.execute(container) is container
    template.execute(DataContainer())
    assert len(calls) == 1 and calls[0].pretrained == "yolo11s"
    assert container.generic_data["trainer"]["best_model"] == checkpoint


def test_missing_data_and_resume(tmp_path: Path, tiny_dataset: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Dataset YAML"):
        make_template(tmp_path / "missing.yaml")
    with pytest.raises(FileNotFoundError, match="Resume checkpoint"):
        make_template(tiny_dataset, resume=str(tmp_path / "missing.pt"))


def test_training_error_propagates(monkeypatch: pytest.MonkeyPatch, tiny_dataset: Path) -> None:
    def fail(config):
        raise RuntimeError("training failed")

    monkeypatch.setattr(train_module, "train_detector", fail)
    container = DataContainer()
    with pytest.raises(RuntimeError, match="training failed"):
        make_template(tiny_dataset).execute(container)
    assert "trainer" not in container.generic_data

"""Tests for GlassboxYOLOVal. Only the call into glassbox-yolo is replaced by a recording fake."""

import pytest

from conftest import metadata
from pydantic import ValidationError
from sinapsis.data_transport import DataContainer

from sinapsis_glassbox_yolo.templates import glassbox_yolo_val as val_module
from sinapsis_glassbox_yolo.templates.glassbox_yolo_val import (
    GlassboxYOLOVal,
    GlassboxYOLOValAttributes,
)

METRICS = {
    "val_loss": 1.0,
    "val_box_loss": 0.4,
    "val_cls_loss": 0.4,
    "val_dfl_loss": 0.2,
    "precision": 0.8,
    "recall": 0.7,
    "mAP50": 0.6,
    "mAP50-95": 0.4,
    "fitness": 0.42,
}


@pytest.fixture
def validate_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    calls: list[tuple] = []

    def fake_validate(weights, **kwargs):
        calls.append((weights, kwargs))
        return dict(METRICS)

    monkeypatch.setattr(val_module, "validate", fake_validate)
    return calls


@pytest.fixture
def checkpoint(tmp_path) -> str:
    path = tmp_path / "best.pt"
    path.write_bytes(b"")
    return str(path)


def make_template(**attributes: object) -> GlassboxYOLOVal:
    return GlassboxYOLOVal({"metadata": metadata("validator"), **attributes})


def test_attribute_defaults(checkpoint: str) -> None:
    attrs = GlassboxYOLOValAttributes(weights=checkpoint)
    assert (attrs.data, attrs.batch_size, attrs.imgsz, attrs.device) == (None, 32, None, "auto")
    assert (attrs.workers, attrs.use_ema, attrs.per_class) == (0, True, False)


@pytest.mark.parametrize("sources", [{}, {"weights": "a.pt", "weights_generic_key": "Train"}])
def test_exactly_one_weights_source_is_required(sources: dict) -> None:
    with pytest.raises(ValidationError, match="exactly one"):
        GlassboxYOLOValAttributes(**sources)


@pytest.mark.parametrize("bad", [{"batch_size": 0}, {"workers": -1}, {"imgsz": 0}])
def test_invalid_attributes_are_rejected(checkpoint: str, bad: dict) -> None:
    with pytest.raises(ValidationError):
        GlassboxYOLOValAttributes(weights=checkpoint, **bad)


def test_missing_checkpoint_fails_at_initialization(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="Checkpoint"):
        make_template(weights=str(tmp_path / "nope.pt"))


def test_missing_dataset_fails_at_initialization(checkpoint: str, tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="Dataset YAML"):
        make_template(weights=checkpoint, data=str(tmp_path / "nope.yaml"))


def test_execute_passes_attributes_to_glassbox_yolo(
    validate_calls: list, checkpoint: str, tmp_path
) -> None:
    data = tmp_path / "data.yaml"
    data.write_text("val: images/val\n")
    container = DataContainer()

    result = make_template(
        weights=checkpoint,
        data=str(data),
        batch_size=8,
        imgsz=320,
        device="cpu",
        workers=1,
        use_ema=False,
        per_class=True,
    ).execute(container)

    assert result is container
    ((weights, kwargs),) = validate_calls
    assert weights == checkpoint
    assert kwargs == {
        "data": str(data),
        "batch": 8,
        "imgsz": 320,
        "device": "cpu",
        "workers": 1,
        "use_ema": False,
        "per_class": True,
    }


def test_metrics_are_stored_under_instance_name(validate_calls: list, checkpoint: str) -> None:
    container = DataContainer()

    make_template(weights=checkpoint).execute(container)

    assert container.generic_data["validator"] == METRICS
    assert (
        validate_calls[0][1]["data"] is None
    )  # None lets glassbox-yolo use the dataset recorded in the checkpoint


def test_weights_are_taken_from_upstream_training(validate_calls: list, checkpoint: str) -> None:
    container = DataContainer(
        generic_data={"GlassboxYOLOTrain": {"best_model": checkpoint, "epochs": 3}}
    )

    make_template(weights_generic_key="GlassboxYOLOTrain").execute(container)

    assert validate_calls[0][0] == checkpoint


@pytest.mark.parametrize("upstream", [{}, {"GlassboxYOLOTrain": {"epochs": 3}}])
def test_missing_upstream_checkpoint_is_an_error(validate_calls: list, upstream: dict) -> None:
    template = make_template(weights_generic_key="GlassboxYOLOTrain")

    with pytest.raises(ValueError, match="best_model"):
        template.execute(DataContainer(generic_data=upstream))
    assert validate_calls == []


def test_upstream_checkpoint_that_does_not_exist_is_an_error(
    validate_calls: list, tmp_path
) -> None:
    container = DataContainer(
        generic_data={"GlassboxYOLOTrain": {"best_model": str(tmp_path / "gone.pt")}}
    )

    with pytest.raises(FileNotFoundError):
        make_template(weights_generic_key="GlassboxYOLOTrain").execute(container)


def test_validation_runs_once_by_default(validate_calls: list, checkpoint: str) -> None:
    template = make_template(weights=checkpoint)

    template.execute(DataContainer())
    template.execute(DataContainer())

    assert len(validate_calls) == 1

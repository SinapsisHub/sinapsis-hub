"""Inference Template tests using the real Sinapsis framework and a fake detector."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from glassbox_yolo import Detection, DetectionResult
from pydantic import ValidationError


from conftest import make_packet, metadata
from sinapsis.data_transport import DataContainer, ImageAnnotations, ImageColor

from sinapsis_glassbox_yolo.templates import glassbox_yolo_inference as inference_module
from sinapsis_glassbox_yolo.templates.glassbox_yolo_inference import (
    GlassboxYOLOInference,
    GlassboxYOLOInferenceAttributes,
)


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch, checkpoint: str):
    state = SimpleNamespace(loads=[], batches=[], names={0: "person", 1: "car"}, fail=False)

    def load(weights, **kwargs):
        state.loads.append((weights, kwargs))
        if state.fail:
            raise RuntimeError("load failed")

        def predict(images, *, options):
            state.batches.append((images, options))
            return [
                DetectionResult(
                    image.shape[:2],
                    (
                        Detection((1, 2, 5, 7), 0.9, 1, "car"),
                        Detection((0, 0, 3, 4), 0.8, 0, "person"),
                    ),
                )
                for image in images
            ]

        return SimpleNamespace(
            checkpoint=Path(checkpoint if weights.startswith("yolo11") else weights),
            names=state.names.copy(),
            predict=predict,
        )

    monkeypatch.setattr(inference_module.GlassboxYOLO, "from_pretrained", load)
    return state


def make_template(**attributes: object) -> GlassboxYOLOInference:
    return GlassboxYOLOInference({"metadata": metadata("detector"), "device": "cpu", **attributes})


@pytest.mark.parametrize(
    "attributes",
    [
        {},
        {"weights": "a.pt", "weights_generic_key": "Train"},
        {"weights": "yolo11n", "imgsz": 63},
        {"weights": "yolo11n", "batch_size": 0},
        {"weights": "yolo11n", "conf_threshold": 1.5},
    ],
)
def test_invalid_configuration(attributes: dict) -> None:
    with pytest.raises(ValidationError):
        GlassboxYOLOInferenceAttributes(**attributes)


def test_lazy_load_batched_prediction_and_annotations(backend, checkpoint: str) -> None:
    template = make_template(weights="yolo11n", batch_size=2, imgsz=320, labels_to_keep=["car"])
    assert not backend.loads
    template.execute(DataContainer())
    assert not backend.loads
    packets = [make_packet(fill=i) for i in range(5)]
    existing = ImageAnnotations(label_str="existing")
    packets[0].annotations.append(existing)
    container = DataContainer(images=packets)
    assert template.execute(container) is container
    assert len(backend.loads) == 1 and backend.loads[0][0] == "yolo11n"
    assert [len(images) for images, _ in backend.batches] == [2, 2, 1]
    assert backend.batches[0][1].imgsz == 320
    assert packets[0].annotations[0] is existing
    car = packets[0].annotations[-1]
    assert (car.label, car.label_str, car.bbox.x, car.bbox.y, car.bbox.w, car.bbox.h, car.area) == (
        1,
        "car",
        1,
        2,
        4,
        5,
        20,
    )
    assert [int(packet.content.max()) for packet in packets] == list(range(5))
    template.execute(DataContainer(images=[make_packet()]))
    assert len(backend.loads) == 1


def test_color_metadata_and_empty_filter(backend, checkpoint: str) -> None:
    packet = make_packet(color_space=ImageColor.RGB)
    packet.content[..., 0] = 255
    make_template(weights=checkpoint, labels_to_keep=[]).execute(DataContainer(images=[packet]))
    assert backend.batches[0][0][0][0, 0].tolist() == [0, 0, 255]
    assert not packet.annotations


def test_invalid_packet_does_not_partially_annotate(backend, checkpoint: str) -> None:
    first, second = make_packet(), make_packet(dtype=np.float32)
    template = make_template(weights=checkpoint, batch_size=1)
    with pytest.raises(TypeError):
        template.execute(DataContainer(images=[first, second]))
    assert not first.annotations and not second.annotations


def test_same_path_replacement_and_reset(backend, checkpoint: str) -> None:
    template = make_template(weights_generic_key="Train")

    def container():
        return DataContainer(
            images=[make_packet()], generic_data={"Train": {"best_model": checkpoint}}
        )

    template.execute(container())
    template.execute(DataContainer(images=[make_packet()]))
    assert len(backend.loads) == 1
    Path(checkpoint).write_bytes(b"new weights at same path")
    template.execute(container())
    assert len(backend.loads) == 2
    template.reset_state()
    template.execute(container())
    assert len(backend.loads) == 3


def test_invalid_upstream_is_not_silently_reused(backend, checkpoint: str) -> None:
    template = make_template(weights_generic_key="Train")
    template.execute(
        DataContainer(images=[make_packet()], generic_data={"Train": {"best_model": checkpoint}})
    )
    with pytest.raises(ValueError, match="best_model"):
        template.execute(
            DataContainer(images=[make_packet()], generic_data={"Train": {"best_model": None}})
        )


def test_failed_reload_keeps_old_model(backend, checkpoint: str) -> None:
    template = make_template(weights_generic_key="Train")
    template.execute(
        DataContainer(images=[make_packet()], generic_data={"Train": {"best_model": checkpoint}})
    )
    prior = template._detector
    Path(checkpoint).write_bytes(b"replacement")
    backend.fail = True
    with pytest.raises(RuntimeError, match="load failed"):
        template.execute(
            DataContainer(
                images=[make_packet()], generic_data={"Train": {"best_model": checkpoint}}
            )
        )
    assert template._detector is prior

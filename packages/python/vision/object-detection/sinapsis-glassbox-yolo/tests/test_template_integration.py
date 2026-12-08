"""Exercise training, validation and inference across actual Templates on CPU."""

from pathlib import Path

import numpy as np
import pytest
from conftest import metadata
from sinapsis.data_transport import DataContainer, ImageColor, ImagePacket

from sinapsis_glassbox_yolo.templates.glassbox_yolo_inference import GlassboxYOLOInference
from sinapsis_glassbox_yolo.templates.glassbox_yolo_train import GlassboxYOLOTrain
from sinapsis_glassbox_yolo.templates.glassbox_yolo_val import GlassboxYOLOVal


@pytest.mark.integration
def test_template_training_validation_prediction(tiny_dataset: Path, tmp_path: Path) -> None:
    trainer = GlassboxYOLOTrain(
        {
            "metadata": metadata("Train"),
            "config": {
                "data": str(tiny_dataset),
                "epochs": 1,
                "imgsz": 64,
                "batch_size": 4,
                "device": "cpu",
                "project": str(tmp_path / "runs"),
                "extra": {"nc": 2},
                "seed": 42,
                "mosaic": 0,
            },
        }
    )
    validator = GlassboxYOLOVal(
        {
            "metadata": metadata("Validate"),
            "weights_generic_key": "Train",
            "device": "cpu",
            "batch_size": 4,
        }
    )
    detector = GlassboxYOLOInference(
        {
            "metadata": metadata("Detect"),
            "weights_generic_key": "Train",
            "device": "cpu",
            "imgsz": 64,
            "conf_threshold": 0.0,
            "max_detections": 5,
        }
    )
    container = trainer.execute(DataContainer())
    assert Path(container.generic_data["Train"]["best_model"]).is_file()
    container = validator.execute(container)
    assert "mAP50-95" in container.generic_data["Validate"]
    container.images.append(
        ImagePacket(content=np.zeros((64, 64, 3), dtype=np.uint8), color_space=ImageColor.RGB)
    )
    container = detector.execute(container)
    assert len(container.images) == 1 and len(container.images[0].annotations) <= 5

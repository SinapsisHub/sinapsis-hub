"""Shared fixtures for tests using the real Glassbox library."""

from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image


@pytest.fixture
def tiny_dataset(tmp_path: Path) -> Path:
    """Create a small two-class YOLO dataset without network access."""
    root = tmp_path / "dataset"
    for split, count in (("train", 8), ("val", 4)):
        images, labels = root / "images" / split, root / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for index in range(count):
            image = np.zeros((64, 64, 3), dtype=np.uint8)
            image[16:48, 16:48, index % 2] = 255
            Image.fromarray(image).save(images / f"{index}.png")
            (labels / f"{index}.txt").write_text(f"{index % 2} 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    config = root / "data.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "path": str(root),
                "train": "images/train",
                "val": "images/val",
                "names": ["red", "green"],
            }
        ),
        encoding="utf-8",
    )
    return config


@pytest.fixture
def checkpoint(tmp_path: Path) -> str:
    """A file to stand in for a checkpoint when detector calls are mocked."""
    path = tmp_path / "best.pt"
    path.write_bytes(b"checkpoint")
    return str(path)


def metadata(name: str):
    """Attach the same metadata an Agent attaches to a Template."""
    from sinapsis.template import TemplateMetadata

    return TemplateMetadata(template_instance_name=name, agent_name="test_agent")


def make_packet(
    shape: tuple[int, ...] = (8, 8, 3), dtype: type = np.uint8, color_space=None, fill: int = 0
):
    """Create a packet for a framework-dependent test."""
    from sinapsis.data_transport import ImagePacket

    return ImagePacket(content=np.full(shape, fill, dtype=dtype), color_space=color_space)

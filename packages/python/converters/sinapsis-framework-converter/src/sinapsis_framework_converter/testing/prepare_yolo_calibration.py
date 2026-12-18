"""Prepare local representative RGB FP32 NCHW inputs for YOLO ONNX PTQ.

The resize and normalization deliberately match the existing Glassbox fixture.
No models or images are downloaded. Use a calibration set distinct from evaluation.
"""
import argparse
from pathlib import Path
import random

import numpy as np
from PIL import Image


def prepare(root: Path, images: Path, count: int) -> Path:
    if count < 1:
        raise ValueError("Calibration image count must be positive")
    with np.load(root / "data/yolo_inputs.npz", allow_pickle=False) as data:
        if len(data.files) != 1:
            raise ValueError("Expected the single-input Glassbox fixture")
        name = data.files[0]
        reference = data[name]
    if reference.shape != (1, 3, 640, 640) or reference.dtype != np.float32:
        raise ValueError("Expected the 640x640 FP32 NCHW Glassbox fixture")
    paths = sorted(p for p in images.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and p.is_file())
    random.Random(42).shuffle(paths)
    samples = np.empty((count, 3, 640, 640), dtype=np.float32)
    selected = 0
    for path in paths:
        with Image.open(path) as image:
            rgb = image.convert("RGB").resize((640, 640), Image.Resampling.BILINEAR)
            sample = (np.asarray(rgb, dtype=np.float32) / np.float32(255)).transpose(2, 0, 1)
        if np.array_equal(sample, reference[0]):
            continue
        samples[selected] = sample
        selected += 1
        if selected == count:
            break
    if selected < count:
        raise ValueError(f"Need {count} calibration images separate from the evaluation fixture; found {selected}")
    output = root / "data/yolo_calibration.npz"
    np.savez(output, **{name: samples})
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    print(prepare(args.root, args.images, args.count))


if __name__ == "__main__":
    main()

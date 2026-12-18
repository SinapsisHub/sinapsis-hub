"""Verify the calibration fixture without downloading model weights."""
import numpy as np
import pytest


def test_yolo_calibration_matches_preprocessing_and_skips_reference(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    from sinapsis_framework_converter.testing.prepare_yolo_calibration import prepare

    data = tmp_path / "data"
    data.mkdir()
    images = tmp_path / "images"
    images.mkdir()
    reference = np.zeros((1, 3, 640, 640), dtype=np.float32)
    np.savez(data / "yolo_inputs.npz", images=reference)
    Image.new("RGB", (4, 4), (0, 0, 0)).save(images / "reference.png")
    Image.new("RGB", (4, 4), (255, 128, 0)).save(images / "calibration.png")
    output = prepare(tmp_path, images, 1)
    with np.load(output, allow_pickle=False) as samples:
        assert samples.files == ["images"]
        assert samples["images"].shape == reference.shape
        assert samples["images"].dtype == np.float32
        np.testing.assert_allclose(samples["images"][0, :, 0, 0], [1, 128 / 255, 0])
    with pytest.raises(ValueError, match="Need 2 calibration images"):
        prepare(tmp_path, images, 2)

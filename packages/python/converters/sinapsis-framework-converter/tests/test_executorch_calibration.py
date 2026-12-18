"""Validate calibration before importing an accelerator or quantizer."""
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from sinapsis_framework_converter.backends.executorch_quantization import calibration_batches
from sinapsis_framework_converter.schemas.mobile import TorchExecuTorchConverterArgs


class Example:
    """Tiny duck-typed CPU tensor for input validation."""

    def __init__(self) -> None:
        self.value = np.zeros((1, 3, 4, 4), dtype=np.float32)
        self.ndim = self.value.ndim
        self.shape = self.value.shape

    def detach(self) -> "Example":
        return self

    def cpu(self) -> "Example":
        return self

    def numpy(self) -> np.ndarray:
        return self.value


def test_calibration(tmp_path: Path) -> None:
    """Require complete finite batches and exact example dtype."""
    path = tmp_path / "calibration.npz"
    data = np.ones((4, 3, 4, 4), dtype=np.float32)
    np.savez(path, images=data)
    assert len(calibration_batches(path, ["images"], (Example(),))) == 4
    for invalid in (data.astype(np.float64), data[:, :, :2, :], data[:0], data * np.nan):
        np.savez(path, images=invalid)
        with pytest.raises(ValueError):
            calibration_batches(path, ["images"], (Example(),))
    with pytest.raises(ValidationError):
        TorchExecuTorchConverterArgs(quantization="int8")
    with pytest.raises(ValidationError):
        TorchExecuTorchConverterArgs(calibration_data=path)

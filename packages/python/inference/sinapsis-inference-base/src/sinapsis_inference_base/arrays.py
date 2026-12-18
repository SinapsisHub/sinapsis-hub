"""Local named numeric arrays. Not a wire protocol or a framework Packet."""
from collections.abc import Mapping

import numpy as np


def named_arrays(value: object) -> dict[str, np.ndarray]:
    """Validate named numeric inputs without silently casting or copying."""
    if not isinstance(value, Mapping) or not value:
        raise ValueError("Expected a nonempty mapping of model input names to NumPy arrays")
    arrays = {}
    for name, array in value.items():
        if not isinstance(name, str) or not name or not isinstance(array, np.ndarray):
            raise TypeError("Model inputs must be named NumPy arrays")
        if array.dtype.kind not in "biufc" or not array.size:
            raise ValueError(f"Unsupported or empty input {name}: {array.dtype}, {array.shape}")
        arrays[name] = array
    return arrays


def image_input(content: np.ndarray, layout: str) -> np.ndarray:
    """Add a batch axis to preprocessed HWC content; no normalization or dtype conversion."""
    if not isinstance(content, np.ndarray) or content.ndim != 3 or not content.size:
        raise ValueError("Expected a nonempty HWC image array")
    if layout == "NCHW":
        return content.transpose(2, 0, 1)[None, ...]
    if layout == "NHWC":
        return content[None, ...]
    raise ValueError(f"Unsupported layout: {layout}")

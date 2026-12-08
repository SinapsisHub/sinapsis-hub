"""Image normalization at the Sinapsis/Glassbox boundary."""

from enum import StrEnum

import numpy as np
from numpy.typing import NDArray


class ColorSpace(StrEnum):
    """Supported channel orders for colour images."""

    RGB = "RGB"
    BGR = "BGR"
    RGBA = "RGBA"
    BGRA = "BGRA"
    GRAY = "GRAY"


def to_bgr(image: NDArray[np.generic], color_space: str) -> NDArray[np.uint8]:
    """Return a contiguous HWC uint8 BGR image without modifying the input.

    Grayscale images are expanded to three channels. Four-channel images lose
    alpha; unsupported channel orders and non-uint8 inputs are rejected.
    """
    if image.dtype != np.uint8:
        raise TypeError(f"Expected uint8 image, got {image.dtype}.")
    if not image.size:
        raise ValueError("Image must not be empty.")
    if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
        return np.ascontiguousarray(np.repeat(image.reshape(*image.shape[:2], 1), 3, axis=2))
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError(f"Unsupported image shape: {image.shape}.")
    color = color_space.upper()
    if color not in (ColorSpace.RGB, ColorSpace.BGR, ColorSpace.RGBA, ColorSpace.BGRA):
        raise ValueError(f"Unsupported color space for colour image: {color_space}.")
    if color in (ColorSpace.RGBA, ColorSpace.BGRA) and image.shape[2] != 4:
        raise ValueError(f"{color} requires four channels.")
    channels = image[..., :3]
    return np.ascontiguousarray(
        channels[..., ::-1] if color in (ColorSpace.RGB, ColorSpace.RGBA) else channels
    )

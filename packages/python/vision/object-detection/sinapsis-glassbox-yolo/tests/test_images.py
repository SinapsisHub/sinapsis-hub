"""Tests for the pure image adapter."""

import numpy as np
import pytest

from sinapsis_glassbox_yolo.helpers.images import to_bgr


@pytest.mark.parametrize(
    "color,pixel,expected",
    [
        ("RGB", [255, 0, 1], [1, 0, 255]),
        ("BGR", [1, 0, 255], [1, 0, 255]),
        ("RGBA", [255, 0, 1, 99], [1, 0, 255]),
        ("BGRA", [1, 0, 255, 99], [1, 0, 255]),
    ],
)
def test_channel_order(color: str, pixel: list[int], expected: list[int]) -> None:
    image = np.array([[pixel]], dtype=np.uint8)
    before = image.copy()
    result = to_bgr(image, color)
    assert result[0, 0].tolist() == expected and result.flags.c_contiguous
    np.testing.assert_array_equal(image, before)


@pytest.mark.parametrize("shape", [(4, 5), (4, 5, 1)])
def test_gray(shape: tuple[int, ...]) -> None:
    result = to_bgr(np.full(shape, 64, dtype=np.uint8), "GRAY")
    assert result.shape == (4, 5, 3) and result.min() == result.max() == 64


@pytest.mark.parametrize("shape", [(0, 2, 3), (3, 3, 2), (2,), (2, 2, 5)])
def test_bad_shapes(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        to_bgr(np.zeros(shape, dtype=np.uint8), "RGB")


@pytest.mark.parametrize("dtype", [np.float32, np.uint16, np.int64])
def test_bad_dtype(dtype: type) -> None:
    with pytest.raises(TypeError):
        to_bgr(np.zeros((2, 2, 3), dtype=dtype), "RGB")


def test_unsupported_color_space() -> None:
    with pytest.raises(ValueError, match="color space"):
        to_bgr(np.zeros((2, 2, 3), dtype=np.uint8), "HSV")

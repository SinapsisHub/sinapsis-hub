import numpy as np
import pytest
from sinapsis_inference_base.arrays import image_input, named_arrays


def test_named_arrays_no_copy():
    x = np.ones((2, 3), dtype=np.float32)
    assert named_arrays({"x": x})["x"] is x
    with pytest.raises(TypeError):
        named_arrays({"x": [1]})
    with pytest.raises(ValueError):
        named_arrays({"x": np.empty(0)})


def test_image_layout():
    x = np.zeros((3, 4, 2), dtype=np.uint8)
    y = image_input(x, "NCHW")
    assert y.shape == (1, 2, 3, 4)
    assert np.shares_memory(x, y)
    assert image_input(x, "NHWC").shape == (1, 3, 4, 2)

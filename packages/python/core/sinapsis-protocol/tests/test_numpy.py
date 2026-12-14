import pytest

np = pytest.importorskip("numpy")

from sinapsis_protocol import deserialize, serialize


def test_numpy_roundtrip():
    value = np.arange(12, dtype=np.float32).reshape(3, 4)[:, ::2]
    restored = deserialize(serialize(value))
    assert restored.dtype == value.dtype
    assert restored.shape == value.shape
    assert np.array_equal(restored, value)


def test_numpy_contiguous_and_noncontiguous_roundtrip():
    value = np.arange(3 * 100 * 100, dtype=np.float32).reshape(3, 100, 100)[:, ::2, :]
    restored = deserialize(serialize(value))
    assert restored.dtype == value.dtype
    assert restored.shape == value.shape
    assert restored.flags.c_contiguous
    assert np.array_equal(restored, value)

import time

import pytest

torch = pytest.importorskip("torch")

from sinapsis_protocol import deserialize, serialize


def test_torch_roundtrip():
    value = torch.arange(3 * 64 * 64, dtype=torch.float32).reshape(3, 64, 64)
    restored = deserialize(serialize(value))
    assert restored.dtype == value.dtype
    assert tuple(restored.shape) == tuple(value.shape)
    assert torch.equal(restored, value)


def test_torch_serialization_is_not_pathologically_slow():
    value = torch.arange(1024 * 1024, dtype=torch.float32).reshape(1024, 1024)
    started = time.perf_counter()
    packet = serialize(value)
    elapsed = time.perf_counter() - started
    assert elapsed < 5.0, f"1024x1024 tensor serialization took {elapsed:.3f}s"
    restored = deserialize(packet)
    assert torch.equal(restored, value)

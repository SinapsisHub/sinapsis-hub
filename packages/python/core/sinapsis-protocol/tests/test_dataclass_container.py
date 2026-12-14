from pathlib import Path

import msgpack
import numpy as np
import pytest
import torch

pytest.importorskip("sinapsis.data_transport")

from sinapsis.data_transport import BinaryPacket, DataContainer, ImagePacket, TextPacket

from sinapsis_protocol import LocalArtifactStore, ProtocolSentinel, deserialize_data_container, serialize_data_container


def test_data_container_roundtrip():
    image = np.arange(300, dtype=np.float32).reshape(3, 10, 10)
    tensor = torch.arange(36000000, dtype=torch.float64).reshape(3, 3000, 4000)
    container = DataContainer(
        images=[ImagePacket(content=image)],
        texts=[TextPacket(content="hello")],
        binary_data=[BinaryPacket(content=b"binary-data")],
        generic_data={"tensor": tensor},
    )

    packet = serialize_data_container(container)

    raw = msgpack.unpackb(packet, raw=False, strict_map_key=False)
    assert raw["protocol"] == "sinapsis-data"
    assert raw["kind"] == "container"

    restored = deserialize_data_container(packet)
    assert isinstance(restored, DataContainer)
    assert np.array_equal(restored.images[0].content, image)
    assert restored.texts[0].content == "hello"
    assert restored.binary_data[0].content == b"binary-data"
    assert torch.equal(restored.generic_data["tensor"], tensor)


def test_data_container_file_path_content(tmp_path: Path):
    source = tmp_path / "payload.txt"
    source.write_text("hello from artifact")

    container = DataContainer(images=[ImagePacket(content=source)])
    store = LocalArtifactStore(tmp_path / "staging", "user", "agent")

    packet = serialize_data_container(container, artifact_store=store)
    restored = deserialize_data_container(packet, artifact_store=store)

    assert restored.images[0].content == b"hello from artifact"


def test_empty_data_container_sentinel():
    container = DataContainer()
    packet = serialize_data_container(container)
    assert deserialize_data_container(packet) is ProtocolSentinel.EMPTY_CONTAINER


def test_artifact_store_distinguishes_same_filename(tmp_path: Path):
    store = LocalArtifactStore(tmp_path / "staging", "user", "agent")
    first = b"first payload"
    second = b"second payload"

    first_ref = store.put_bytes(first, filename="tensor.bin")
    second_ref = store.put_bytes(second, filename="tensor.bin")

    assert first_ref.filename == second_ref.filename == "tensor.bin"
    assert first_ref.artifact_id != second_ref.artifact_id
    assert store.read_bytes(first_ref) == first
    assert store.read_bytes(second_ref) == second

from pathlib import Path

import msgpack
import pytest

from sinapsis_protocol import LocalArtifactStore, ProtocolSentinel, deserialize, serialize


def test_empty_container_fast_path():
    class Empty:
        is_empty = True

    packet = serialize(Empty())
    assert deserialize(packet) is ProtocolSentinel.EMPTY_CONTAINER


def test_roundtrip_primitives():
    value = {"message": "hello", "values": [1, 2, 3], "binary": b"abc"}
    assert deserialize(serialize(value)) == value


def test_unknown_extension_rejected():
    packet = msgpack.packb(msgpack.ExtType(43, b"x"), use_bin_type=True)
    with pytest.raises(Exception):
        deserialize(packet)


def test_file_staging(tmp_path: Path):
    source = tmp_path / "hello.txt"
    source.write_text("hello")
    store = LocalArtifactStore(tmp_path / "staging", "user", "agent")
    packet = serialize(Path(source), artifact_store=store)
    assert deserialize(packet, artifact_store=store) == b"hello"

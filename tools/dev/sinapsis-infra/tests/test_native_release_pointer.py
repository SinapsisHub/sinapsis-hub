"""Test semantic release pointers and Linux CUDA companion archives."""

import hashlib
from pathlib import Path

import pytest

from sinapsis_infra.core.errors import InfraError
from sinapsis_infra.core.models import Acceleration, Target
from sinapsis_infra.runtimes.llama_cpp import native

VERSION = "v1.0.0"
NIGHTLY = "b12359"
LINUX = Target("linux", "amd64")
CUDA = "12.8"
SERVER = f"llama-{NIGHTLY}-bin-ubuntu-cuda-{CUDA}-x64.tar.gz"
RUNTIME = f"cudart-{SERVER}"
POINTER_CONTENT = f"{NIGHTLY}\n".encode()


def asset(tag: str, name: str, content: bytes = b"archive") -> dict[str, object]:
    """Construct a release fixture with the official asset metadata shape."""
    return {
        "name": name,
        "browser_download_url": f"{native.REPO}/releases/download/{tag}/{name}",
        "digest": f"sha256:{hashlib.sha256(content).hexdigest()}",
    }


def test_linux_companion() -> None:
    """Linux binaries must include a matching runtime when provided upstream."""
    assets = [asset(NIGHTLY, SERVER), asset(NIGHTLY, RUNTIME)]
    result = native.choose_assets(assets, LINUX, Acceleration.CUDA, CUDA)
    assert [item.name for item in result] == [SERVER, RUNTIME]
    assert not native.choose_assets(assets, LINUX, Acceleration.CUDA, "13.0")


def test_semantic_release_pointer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Follow the pinned official pointer rather than guessing another release."""
    releases = {
        VERSION: [asset(VERSION, native.NIGHTLY_TAG_ASSET, POINTER_CONTENT)],
        NIGHTLY: [asset(NIGHTLY, SERVER), asset(NIGHTLY, RUNTIME)],
    }
    monkeypatch.setattr(native, "release_assets", releases.__getitem__)

    def download(url: str, path: Path) -> str:
        assert url == f"{native.REPO}/releases/download/{VERSION}/{native.NIGHTLY_TAG_ASSET}"
        path.write_bytes(POINTER_CONTENT)
        return hashlib.sha256(POINTER_CONTENT).hexdigest()

    monkeypatch.setattr(native, "fetch", download)
    result = native.resolve_native(VERSION, LINUX, Acceleration.CUDA, False, CUDA)
    assert [item.name for item in result] == [SERVER, RUNTIME]
    assert all(f"/{NIGHTLY}/" in item.url for item in result)


def test_invalid_pointer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject a pointer even if its digest matches but its content is unsafe."""
    content = b"../untrusted"
    monkeypatch.setattr(native, "release_assets", lambda _: [asset(VERSION, native.NIGHTLY_TAG_ASSET, content)])

    def download(_url: str, path: Path) -> str:
        path.write_bytes(content)
        return hashlib.sha256(content).hexdigest()

    monkeypatch.setattr(native, "fetch", download)
    with pytest.raises(InfraError, match="Invalid nightly release pointer"):
        native.resolve_native(VERSION, LINUX, Acceleration.CUDA, False, CUDA)


def test_runtime_copy(tmp_path: Path) -> None:
    """Copy libraries from a companion directory without replacing existing files."""
    source, dest = tmp_path / "runtime", tmp_path / "bin"
    source.mkdir()
    dest.mkdir()
    (source / "libcudart.so.12").write_bytes(b"runtime")
    (source / "libcublas.so.12").write_bytes(b"new")
    (dest / "libcublas.so.12").write_bytes(b"existing")
    native.copy_runtime_libraries(source, dest, LINUX)
    assert (dest / "libcudart.so.12").read_bytes() == b"runtime"
    assert (dest / "libcublas.so.12").read_bytes() == b"existing"

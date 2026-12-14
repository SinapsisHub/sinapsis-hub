"""Resolve and install standalone llama.cpp, without altering the host PATH."""

import hashlib
import json
import re
import shutil
import tarfile
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import cast

from sinapsis.logging import sinapsis_logger

from sinapsis_infra.core.commands import Runner, checked
from sinapsis_infra.core.constants import BUILD_TIMEOUT
from sinapsis_infra.core.errors import CompatibilityError, InfraError
from sinapsis_infra.core.models import Acceleration, NativeArtifact, Target
from sinapsis_infra.runtimes.spec import incompatible

REPO = "https://github.com/ggml-org/llama.cpp"
API = "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/"
SERVER = "llama-server"
SOURCE_NAME = "llama-source.tar.gz"
NIGHTLY_TAG_ASSET = "nightly-tag.txt"


def fetch(url: str, path: Path) -> str:
    """Download from an upstream HTTPS endpoint and hash the received bytes."""
    if not url.startswith((REPO + "/", API)):
        raise InfraError(f"Unexpected llama.cpp artifact origin: {url}")
    sinapsis_logger.info("Downloading {}", url)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "sinapsis-infra"})
        with urllib.request.urlopen(request, timeout=90) as response, path.open("wb") as out:
            shutil.copyfileobj(response, out)
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except (OSError, urllib.error.URLError) as exc:
        raise InfraError(f"Cannot download llama.cpp artifact: {exc}") from exc


def release_assets(version: str) -> list[dict[str, object]]:
    """Fetch release assets from the upstream API, not from a Sinapsis registry."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", version):
        raise CompatibilityError("Invalid llama.cpp release tag")
    try:
        request = urllib.request.Request(API + version, headers={"User-Agent": "sinapsis-infra"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data: object = json.load(response)
    except (OSError, urllib.error.URLError, ValueError) as exc:
        raise InfraError(f"Cannot resolve llama.cpp release {version}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("assets"), list):
        raise InfraError("Invalid llama.cpp release response")
    return [cast(dict[str, object], asset) for asset in data["assets"] if isinstance(asset, dict)]


def artifact_from_asset(asset: dict[str, object]) -> NativeArtifact | None:
    """Require a SHA-256 digest and a safe upstream archive name."""
    name, url, digest = (asset.get(key) for key in ("name", "browser_download_url", "digest"))
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9._-]+", name):
        return None
    if not isinstance(url, str) or not url.startswith(REPO + "/releases/download/"):
        return None
    if not isinstance(digest, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        return None
    return NativeArtifact(name, url, digest.removeprefix("sha256:"))


def choose_assets(
    assets: list[dict[str, object]], target: Target, acceleration: Acceleration, cuda_version: str | None = None
) -> tuple[NativeArtifact, ...]:
    """Prefer official binary artifacts matching the resolved CUDA family."""
    os_pattern = {"linux": r"(?:ubuntu|linux)", "windows": "win", "macos": "macos"}[target.os]
    arch_pattern = r"(?:x64|x86_64|amd64)" if target.architecture == "amd64" else r"(?:arm64|aarch64)"
    candidates: list[NativeArtifact] = []
    companions: list[NativeArtifact] = []
    for item in assets:
        artifact = artifact_from_asset(item)
        if not artifact:
            continue
        name = artifact.name.lower()
        if not name.endswith((".zip", ".tar.gz", ".tgz")):
            continue
        if not re.search(rf"-{os_pattern}(?:-|\.)", name) or not re.search(rf"-{arch_pattern}(?:-|\.)", name):
            continue
        if name.startswith("cudart-"):
            if cuda_version and re.search(rf"cuda-?{re.escape(cuda_version)}(?![0-9])", name):
                companions.append(artifact)
            continue
        if "-bin-" not in name:
            continue
        if acceleration == Acceleration.CUDA:
            if not cuda_version or not re.search(rf"cuda-?{re.escape(cuda_version)}(?![0-9])", name):
                continue
        elif any(v in name for v in ("cuda", "vulkan", "rocm", "hip", "sycl", "opencl", "openvino", "kleidiai")):
            continue
        if target.os == "macos" and target.architecture == "arm64" and acceleration == Acceleration.CPU:
            continue  # upstream macOS arm64 binaries include Metal
        candidates.append(artifact)
    if not candidates:
        return ()
    chosen = sorted(candidates, key=lambda a: ("cpu" not in a.name, "avx" in a.name, a.name))[0]
    if acceleration == Acceleration.CUDA:
        if companions:
            return (chosen, sorted(companions, key=lambda a: a.name)[0])
        if target.os == "windows":
            return ()
    return (chosen,)


def nightly_release_tag(assets: list[dict[str, object]], version: str) -> str | None:
    """Resolve a hash-verified upstream release pointer to a numbered binary tag."""
    for item in assets:
        if item.get("name") != NIGHTLY_TAG_ASSET:
            continue
        artifact = artifact_from_asset(item)
        expected_url = f"{REPO}/releases/download/{version}/{NIGHTLY_TAG_ASSET}"
        if artifact is None or artifact.url != expected_url:
            sinapsis_logger.warning("Ignoring unverified nightly release pointer for {}", version)
            return None
        with tempfile.TemporaryDirectory(prefix="sinx-nightly-") as work:
            path = materialize(artifact, Path(work))
            with path.open("rb") as stream:
                content = stream.read(64)
        if not re.fullmatch(rb"b[0-9]+\s*", content) or len(content) == 64:
            raise InfraError(f"Invalid nightly release pointer for {version}")
        tag = content.decode("ascii").strip()
        sinapsis_logger.info("llama.cpp release {} points to binary release {}", version, tag)
        return tag
    return None


def resolve_native(
    version: str, target: Target, acceleration: Acceleration, allow_source: bool, cuda_version: str | None = None
) -> tuple[NativeArtifact, ...]:
    """Resolve a prebuilt standalone archive, or hash the exact source snapshot."""
    assets = release_assets(version)
    artifacts = choose_assets(assets, target, acceleration, cuda_version)
    if not artifacts and (nightly := nightly_release_tag(assets, version)) and nightly != version:
        artifacts = choose_assets(release_assets(nightly), target, acceleration, cuda_version)
    if artifacts:
        return artifacts
    if not allow_source:
        raise incompatible(
            f"No hash-pinned standalone llama.cpp binary for {version} on "
            f"{target.os}/{target.architecture} ({acceleration}, CUDA {cuda_version or 'n/a'}). "
            "Use --allow-source-build or select an available --llama-version."
        )
    url = f"{REPO}/archive/refs/tags/{version}.tar.gz"
    with tempfile.TemporaryDirectory(prefix="sinx-source-") as work:
        digest = fetch(url, Path(work) / SOURCE_NAME)
    return (NativeArtifact(SOURCE_NAME, url, digest, True),)


def materialize(artifact: NativeArtifact, directory: Path) -> Path:
    """Download exactly the archive recorded in the resolved plan."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", artifact.name) or artifact.name in (".", ".."):
        raise InfraError("Unsafe native artifact filename")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / artifact.name
    if fetch(artifact.url, path) != artifact.sha256:
        raise InfraError(f"SHA-256 mismatch for {artifact.name}")
    return path


def extract_archive(path: Path, target: Path) -> None:
    """Reject unsafe archive paths and use Python's tar data filter."""
    target.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                if not (target / member.filename).resolve().is_relative_to(target.resolve()):
                    raise InfraError(f"Unsafe archive member: {member.filename}")
                if (member.external_attr >> 16) & 0o170000 == 0o120000:
                    raise InfraError(f"ZIP symlink rejected: {member.filename}")
            archive.extractall(target)
    else:
        with tarfile.open(path) as archive:
            archive.extractall(target, filter="data")


def server_name(target: Target) -> str:
    """Return the executable name for the target OS."""
    return SERVER + (".exe" if target.os == "windows" else "")


def copy_server_tree(source: Path, dest: Path, target: Target) -> None:
    """Copy the release's executable directory and adjacent shared libraries."""
    paths = sorted(source.rglob(server_name(target)))
    if not paths:
        raise InfraError("llama.cpp archive did not contain llama-server")
    shutil.copytree(paths[0].parent, dest, dirs_exist_ok=True, symlinks=False)
    if target.os != "windows":
        for file in dest.glob("llama-*"):
            if file.is_file() and "." not in file.name:
                file.chmod(file.stat().st_mode | 0o111)


def cmake_flags(acceleration: Acceleration, architectures: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Build a portable API-only server; retain the known UI workaround."""
    flags = (
        "-DCMAKE_BUILD_TYPE=Release",
        "-DLLAMA_BUILD_SERVER=ON",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_UI=OFF",
        "-DLLAMA_USE_PREBUILT_UI=OFF",
        "-DGGML_NATIVE=OFF",
        f"-DGGML_CUDA={'ON' if acceleration == Acceleration.CUDA else 'OFF'}",
        f"-DGGML_METAL={'ON' if acceleration == Acceleration.APPLE else 'OFF'}",
    )
    if acceleration == Acceleration.CUDA:
        if not architectures:
            raise incompatible("CUDA source builds require detected compute architectures.")
        return (*flags, f"-DCMAKE_CUDA_ARCHITECTURES={';'.join(architectures)}")
    if acceleration == Acceleration.APPLE:
        return (*flags, "-DCMAKE_OSX_ARCHITECTURES=arm64", "-DGGML_METAL_EMBED_LIBRARY=ON")
    return flags


def prepare_native(
    runner: Runner,
    artifacts: tuple[NativeArtifact, ...],
    dest: Path,
    target: Target,
    acceleration: Acceleration,
    *,
    defer_source: bool = False,
    architectures: tuple[str, ...] = (),
) -> None:
    """Install binaries or compile the pinned source; Docker can defer compilation."""
    if not artifacts:
        return
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sinx-llama-") as work:
        root = Path(work)
        if artifacts[0].source and defer_source:
            shutil.copy2(materialize(artifacts[0], root), dest / SOURCE_NAME)
            return
        for artifact in artifacts:
            extract_archive(materialize(artifact, root), root / "extracted")
        source = root / "extracted"
        if artifacts[0].source:
            cmake = next(source.glob("*/CMakeLists.txt"), None)
            if cmake is None:
                raise InfraError("Invalid llama.cpp source tree")
            build = root / "build"
            checked(
                runner,
                ("cmake", "-S", str(cmake.parent), "-B", str(build), *cmake_flags(acceleration, architectures)),
                timeout=BUILD_TIMEOUT,
                live=True,
            )
            checked(
                runner,
                ("cmake", "--build", str(build), "--config", "Release", "--parallel", "4", "--target", SERVER),
                timeout=BUILD_TIMEOUT,
                live=True,
            )
            source = build
        copy_server_tree(source, dest, target)
        if len(artifacts) > 1:
            copy_runtime_libraries(root / "extracted", dest, target)


def copy_runtime_libraries(source: Path, dest: Path, target: Target) -> None:
    """Copy companion shared libraries found outside the server executable directory."""
    pattern = "*.dll" if target.os == "windows" else "*.so*"
    for library in sorted(source.rglob(pattern)):
        if library.is_file() and not (dest / library.name).exists():
            shutil.copy2(library, dest / library.name)

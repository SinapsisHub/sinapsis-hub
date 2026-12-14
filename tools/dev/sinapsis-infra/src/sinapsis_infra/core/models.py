"""Immutable infrastructure requests, plans and verification results."""

import hashlib
import json
from dataclasses import asdict, dataclass
from enum import StrEnum

from sinapsis_infra.core.constants import AUTO, DEFAULT_PYTHON, STATE_SCHEMA_VERSION


class Backend(StrEnum):
    """Provisioning mechanism."""

    AUTO = "auto"
    DOCKER = "docker"
    VENV = "venv"


class Acceleration(StrEnum):
    """Requested hardware acceleration family."""

    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"
    APPLE = "apple"
    ROCM = "rocm"
    VULKAN = "vulkan"
    METAL = "metal"
    MPS = "mps"


class Capability(StrEnum):
    """Recognised infrastructure dependencies."""

    TORCH = "torch"
    TRT = "trt"
    TORCH_TRT = "torch-trt"
    LLAMA_CPP = "llama-cpp-python"
    LLAMA_SERVER = "llama-server"
    CUDA_RUNTIME = "cuda-runtime"
    CUDA_DEVEL = "cuda-devel"
    ONNX_GPU = "onnxruntime-gpu"
    ONNX = "onnxruntime"
    FFMPEG = "ffmpeg"
    OPENCV = "opencv"


@dataclass(frozen=True, slots=True)
class ProvisionRequest:
    """User intent, before resolving the target and artifacts."""

    backend: Backend = Backend.AUTO
    acceleration: Acceleration = Acceleration.AUTO
    python: str = DEFAULT_PYTHON
    dependencies: tuple[Capability, ...] = ()
    packages: tuple[str, ...] = ()
    name: str | None = None
    no_build: bool = False
    base_only: bool = False
    allow_source_build: bool = False
    allow_cpu_fallback: bool = False
    metadata_paths: tuple[str, ...] = ()
    packages_auto: bool = True
    llama_version: str = "v1.0.0"
    cuda_version: str = AUTO
    supported_backends: tuple[Backend, ...] = (Backend.VENV, Backend.DOCKER)
    supported_accelerators: tuple[str, ...] = ("any",)
    requires_python: str | None = None
    example_requirements: tuple[str, ...] = ()
    strict_llama_version: bool = False
    native_state_root: str | None = None
    editable_path: str | None = None
    project_file: str | None = None
    local_wheels: tuple[str, ...] = ()
    extra_index_urls: tuple[str, ...] = ()
    internal_indexes: bool = False
    refresh: bool = False


@dataclass(frozen=True, slots=True)
class Target:
    """Execution platform, not necessarily the host platform."""

    os: str
    architecture: str

    @property
    def platform(self) -> str:
        """Return the OCI-style platform identifier."""
        return f"{self.os}/{self.architecture}"


@dataclass(frozen=True, slots=True)
class GPU:
    """An observed accelerator; visibility does not imply usability."""

    name: str
    vendor: str
    compute_capability: str | None = None
    driver_version: str | None = None


@dataclass(frozen=True, slots=True)
class Host:
    """Observed host and interpreter capabilities."""

    target: Target
    native_architecture: str
    python: str
    gpus: tuple[GPU, ...]
    uv_version: str | None
    docker_cli: bool
    rosetta: bool = False
    driver_cuda: str | None = None
    toolkit_cuda: str | None = None


@dataclass(frozen=True, slots=True)
class DockerTarget:
    """Platform and identity reported by the Docker daemon."""

    target: Target
    daemon_id: str
    context: str


@dataclass(frozen=True, slots=True)
class PythonRuntime:
    """Identity of an existing native interpreter."""

    executable: str
    version: str
    target: Target
    executable_sha256: str
    abi: str


@dataclass(frozen=True, slots=True)
class NativeArtifact:
    """Hash-pinned standalone release archive."""

    name: str
    url: str
    sha256: str
    source: bool = False


@dataclass(frozen=True, slots=True)
class EditableProject:
    """Local development source and its resolved Python metadata identity."""

    path: str
    name: str
    version: str
    extras: tuple[str, ...]
    pyproject_sha256: str


@dataclass(frozen=True, slots=True)
class ProvisionPlan:
    """Concrete resolved profile; only immutable inputs determine its identity."""

    backend: Backend
    acceleration: Acceleration
    target: Target
    python: str
    uv: str
    recipe_sha256: str
    interpreter: PythonRuntime | None = None
    python_image: str | None = None
    uv_image: str | None = None
    schema_version: int = STATE_SCHEMA_VERSION
    capabilities: tuple[Capability, ...] = ()
    packages: tuple[str, ...] = ()
    lock: str = ""
    base_lock: str = ""
    uv_options: tuple[str, ...] = ()
    system_packages: tuple[str, ...] = ()
    build_packages: tuple[str, ...] = ()
    cuda_image: str | None = None
    llama_source: bool = False
    native_artifacts: tuple[NativeArtifact, ...] = ()
    cuda_version: str | None = None
    cuda_architectures: tuple[str, ...] = ()
    native_server: str | None = None
    native_version: str | None = None
    native_server_sha256: str | None = None
    editable: EditableProject | None = None
    project_manifest: str | None = None
    project_lock: str | None = None
    image_repository: str | None = None
    index_options: tuple[str, ...] = ()

    @property
    def fingerprint(self) -> str:
        """Return a stable SHA-256 digest of the resolved inputs."""
        fields = asdict(self)
        # Preserve fingerprints of registered profiles without optional source/runtime references.
        for name in (
            "native_server",
            "native_version",
            "native_server_sha256",
            "editable",
            "project_manifest",
            "project_lock",
            "image_repository",
        ):
            if fields[name] is None:
                del fields[name]
        if not self.index_options:
            fields.pop("index_options")
        encoded = json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class Verification:
    """Observed runtime smoke-test results."""

    python: str
    target: Target
    uv: str
    cpu_ok: bool
    capabilities: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Environment:
    """Verified artifact and its immutable identity."""

    fingerprint: str
    backend: Backend
    artifact: str
    artifact_id: str
    plan: ProvisionPlan
    verification: Verification
    daemon_id: str | None = None
    schema_version: int = STATE_SCHEMA_VERSION

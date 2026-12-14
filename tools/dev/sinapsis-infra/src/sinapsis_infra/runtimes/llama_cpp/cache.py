"""Discover verified native servers and publish shared, immutable runtime installations."""

import hashlib
import json
import re
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from sinapsis.logging import sinapsis_logger

from sinapsis_infra.core.commands import Runner
from sinapsis_infra.core.constants import AUTO, default_root, legacy_root, sinapsis_cache_root
from sinapsis_infra.core.errors import InfraError, StateError
from sinapsis_infra.hardware.detection import json_object, text_field
from sinapsis_infra.core.models import Acceleration, ProvisionPlan, ProvisionRequest, Target
from sinapsis_infra.hardware.cuda import version_parts
from sinapsis_infra.provisioning.storage import Store, atomic_json, object_field, optional_text, text_items
from sinapsis_infra.runtimes.llama_cpp.native import cmake_flags, prepare_native, server_name
from sinapsis_infra.runtimes.llama_cpp.verification import exposes_accelerator

MANIFEST = "runtime.json"
BIN = "bin"
CACHE_SCHEMA = 1
LAUNCH = """
import os, pathlib, subprocess, sys
argv = sys.argv[1:]
exe = pathlib.Path(argv[0])
paths = [str(exe.parent)]
# Legacy native servers may depend on the CUDA wheels in their original venv.
root = exe.parent.parent
for site in (root / 'Lib' / 'site-packages', *root.glob('lib/python*/site-packages')):
    paths.extend(str(p) for pattern in ('nvidia/*/lib', 'nvidia/*/bin') for p in site.glob(pattern) if p.is_dir())
env = os.environ.copy()
key = 'PATH' if sys.platform == 'win32' else 'DYLD_LIBRARY_PATH' if sys.platform == 'darwin' else 'LD_LIBRARY_PATH'
env[key] = os.pathsep.join([*paths, *filter(None, (env.get(key),))])
raise SystemExit(subprocess.run(argv, env=env, check=False).returncode)
"""


@dataclass(frozen=True, slots=True)
class InstalledServer:
    """A usable server observed on the host, not an assertion of upstream provenance."""

    executable: Path
    sha256: str
    version_output: str
    cuda_version: str | None = None


@dataclass(frozen=True, slots=True)
class CacheRecord:
    """Native installation identity and locally recorded binary digest."""

    identity: dict[str, object]
    digest: str

    @property
    def version(self) -> str:
        """Return the upstream release tag recorded at installation."""
        return text_field(self.identity, "version")

    @property
    def cuda_version(self) -> str | None:
        """Return the recorded native CUDA family, if any."""
        return optional_text(self.identity, "cuda_version")


def cache_root() -> Path:
    """Use the shared Sinapsis cache, respecting XDG_CACHE_HOME when absolute."""
    return sinapsis_cache_root() / "runtimes" / "llama-cpp"


def native_command(executable: Path, args: tuple[str, ...]) -> tuple[str, ...]:
    """Launch a native server with its own libraries, independently of application Python."""
    return (sys.executable, "-I", "-c", LAUNCH, str(executable), *args)


def file_hash(path: Path) -> str:
    """Hash an executable to detect replacement of a recorded installation."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def probe_server(runner: Runner, executable: Path, acceleration: Acceleration) -> str:
    """Require successful startup and an actual enumerated accelerator device."""
    result = runner.run(native_command(executable, ("--version",)), timeout=120)
    version = (result.stdout + "\n" + result.stderr).strip()
    if result.returncode or not version:
        raise StateError(f"Server version probe failed for {executable}: {version[-1000:]}")
    if acceleration == Acceleration.CPU:
        return version
    result = runner.run(native_command(executable, ("--list-devices",)), timeout=120)
    output = result.stdout + "\n" + result.stderr
    if result.returncode or not exposes_accelerator(output, acceleration):
        raise StateError(f"Server {executable} does not expose {acceleration}: {output[-1000:]}")
    return version


def matches_version(output: str, version: str) -> bool:
    """Recognize an exact semantic version or numbered upstream build in version output."""
    tag = version.removeprefix("v")
    if re.fullmatch(r"b\d+", tag):
        tag = tag[1:]
    return bool(re.search(rf"\bversion\s*:\s*[vb]?{re.escape(tag)}(?![\w.])", output, re.I))


def runtime_identity(plan: ProvisionPlan, version: str) -> dict[str, object]:
    """Key native installs by binary/build inputs, never Python or application settings."""
    source = any(artifact.source for artifact in plan.native_artifacts)
    return {
        "schema": CACHE_SCHEMA,
        "version": version,
        "target": asdict(plan.target),
        "acceleration": plan.acceleration.value,
        "cuda_version": plan.cuda_version,
        "architectures": list(plan.cuda_architectures) if source else [],
        "artifacts": [asdict(artifact) for artifact in plan.native_artifacts],
        "cmake_flags": list(cmake_flags(plan.acceleration, plan.cuda_architectures)) if source else [],
    }


def identity_digest(identity: dict[str, object]) -> str:
    """Calculate the content-addressed native installation key."""
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def install_path(plan: ProvisionPlan, version: str) -> Path:
    """Return a reusable native binary location without creating directories."""
    return cache_root() / identity_digest(runtime_identity(plan, version)) / BIN / server_name(plan.target)


def read_record(manifest: Path) -> CacheRecord:
    """Validate cache metadata and its content-addressed location."""
    data = json_object(manifest.read_text(encoding="utf-8"))
    identity = object_field(data, "identity")
    digest = text_field(data, "executable_sha256")
    if (
        identity.get("schema") != CACHE_SCHEMA
        or manifest.parent.name != identity_digest(identity)
        or not re.fullmatch(r"[0-9a-f]{64}", digest)
    ):
        raise StateError(f"Invalid native installation identity: {manifest}")
    record = CacheRecord(identity, digest)
    if record.cuda_version is not None:
        version_parts(record.cuda_version)
    return record


def cached_servers(
    request: ProvisionRequest,
    target: Target,
    acceleration: Acceleration,
    cuda_versions: tuple[str, ...],
    architectures: tuple[str, ...],
) -> tuple[tuple[Path, CacheRecord], ...]:
    """Find compatible managed records, preferring the requested release."""
    result: list[tuple[Path, CacheRecord]] = []
    for manifest in sorted(cache_root().glob(f"*/{MANIFEST}")):
        try:
            record = read_record(manifest)
            identity = record.identity
            if request.strict_llama_version and record.version != request.llama_version:
                continue
            if identity.get("target") != asdict(target) or identity.get("acceleration") != acceleration.value:
                continue
            if acceleration == Acceleration.CUDA and record.cuda_version not in cuda_versions:
                continue
            compiled = text_items(identity, "architectures")
            if compiled and not set(architectures).issubset(compiled):
                continue
            result.append((manifest.parent / BIN / server_name(target), record))
        except (InfraError, OSError, ValueError, TypeError) as exc:
            sinapsis_logger.warning("Ignoring invalid native cache record {}: {}", manifest, exc)
    return tuple(
        sorted(
            result,
            key=lambda item: (
                item[1].version == request.llama_version,
                version_parts(item[1].cuda_version) if item[1].cuda_version else (0, 0),
            ),
            reverse=True,
        )
    )


def host_servers(request: ProvisionRequest, target: Target) -> tuple[Path, ...]:
    """Locate PATH, original standalone-installer and previous sinx-infra binaries."""
    name = server_name(target)
    paths: list[Path] = []
    if found := shutil.which(name):
        paths.append(Path(found).absolute())
    # The standalone installer writes a wrapper here, even if it is not on PATH.
    paths.append(Path.home() / ".local" / BIN / name)
    original = Path.home() / ".llama.cpp"
    paths.extend(sorted(original.glob(f"*/{name}")))
    paths.extend(sorted(original.glob(f"*/*/{name}")))
    roots = {default_root(), legacy_root()}
    if request.native_state_root:
        roots.add(Path(request.native_state_root).expanduser())
    for root in sorted(roots):
        paths.extend(sorted((root / "venvs").glob(f"*/{BIN}/{name}")))
        paths.extend(sorted((root / "venvs").glob(f"*/Scripts/{name}")))
    return tuple(dict.fromkeys(paths))


def try_server(
    runner: Runner,
    executable: Path,
    acceleration: Acceleration,
    *,
    digest: str | None = None,
    required_version: str | None = None,
    cuda_version: str | None = None,
) -> InstalledServer | None:
    """Reject stale, incompatible or unverified candidates with diagnostic logging."""
    try:
        if not executable.is_file():
            return None
        observed = file_hash(executable)
        if digest is not None and observed != digest:
            raise StateError("Executable hash changed")
        version = probe_server(runner, executable, acceleration)
        if required_version and not matches_version(version, required_version):
            raise StateError(f"Cannot confirm requested version {required_version}")
        return InstalledServer(executable, observed, version, cuda_version)
    except (InfraError, OSError) as exc:
        sinapsis_logger.debug("Cannot reuse {}: {}", executable, exc)
        return None


def find_server(
    runner: Runner,
    request: ProvisionRequest,
    target: Target,
    acceleration: Acceleration,
    cuda_versions: tuple[str, ...] = (),
    architectures: tuple[str, ...] = (),
) -> InstalledServer | None:
    """Prefer the matching shared cache, then compatible host or legacy installations."""
    for path, record in cached_servers(request, target, acceleration, cuda_versions, architectures):
        if server := try_server(runner, path, acceleration, digest=record.digest, cuda_version=record.cuda_version):
            sinapsis_logger.info("Reusing managed llama-server {}: {}", record.version, path)
            if record.version != request.llama_version:
                sinapsis_logger.warning(
                    "Reusing compatible managed release {} instead of {}; use --llama-version for an exact release.",
                    record.version,
                    request.llama_version,
                )
            return server
    # An unregistered executable cannot establish an exact CUDA toolkit family.
    if request.cuda_version != AUTO:
        return None
    for path in host_servers(request, target):
        if server := try_server(
            runner, path, acceleration, required_version=request.llama_version if request.strict_llama_version else None
        ):
            sinapsis_logger.info("Reusing existing host llama-server: {} ({})", path, acceleration)
            sinapsis_logger.debug("Existing server version: {}", server.version_output)
            if not matches_version(server.version_output, request.llama_version):
                sinapsis_logger.warning(
                    "Existing host server version differs from or cannot confirm {}; reusing compatible acceleration. Use --llama-version to require an exact version.",
                    request.llama_version,
                )
            return server
    return None


def copy_cuda_libraries(venv: Path, destination: Path) -> None:
    """Make a runtime self-contained when CUDA libraries came from locked wheels."""
    for site in (venv / "Lib" / "site-packages", *venv.glob("lib/python*/site-packages")):
        for pattern in ("nvidia/*/lib/*", "nvidia/*/bin/*"):
            for library in sorted(site.glob(pattern)):
                if library.is_file() and not (destination / library.name).exists():
                    shutil.copy2(library, destination / library.name)


def publish_server(runner: Runner, plan: ProvisionPlan, venv: Path) -> None:
    """Build once under the shared cache lock; publish only a verified native tree."""
    if not plan.native_server or not plan.native_version or not plan.native_artifacts:
        raise StateError("Missing native cache installation inputs")
    executable = Path(plan.native_server)
    if executable != install_path(plan, plan.native_version):
        raise StateError("Native cache path does not match the installation identity")
    identity = runtime_identity(plan, plan.native_version)
    destination = executable.parent.parent
    with Store(cache_root()).locked():
        if destination.exists():
            # Never overwrite an immutable installation another profile could reference.
            try:
                record = read_record(destination / MANIFEST)
                if record.identity == identity and try_server(
                    runner, executable, plan.acceleration, digest=record.digest
                ):
                    sinapsis_logger.info("Reusing shared llama-server installation {}", executable)
                    return
            except (InfraError, OSError, ValueError, TypeError) as exc:
                sinapsis_logger.warning("Invalid shared runtime {}: {}", destination, exc)
            raise StateError(f"Invalid native runtime at {destination}; inspect or remove it before retrying.")
        with tempfile.TemporaryDirectory(prefix=".stage-", dir=cache_root()) as work:
            stage = Path(work) / "runtime"
            binaries = stage / BIN
            prepare_native(
                runner,
                plan.native_artifacts,
                binaries,
                plan.target,
                plan.acceleration,
                architectures=plan.cuda_architectures,
            )
            if plan.acceleration == Acceleration.CUDA:
                copy_cuda_libraries(venv, binaries)
            staged = binaries / server_name(plan.target)
            probe_server(runner, staged, plan.acceleration)
            atomic_json(stage / MANIFEST, {"identity": identity, "executable_sha256": file_hash(staged)})
            stage.rename(destination)
        sinapsis_logger.info("Installed shared llama-server: {}", executable)


def verify_planned_server(runner: Runner, plan: ProvisionPlan) -> str:
    """Reverify a runtime reference, including its managed or observed binary hash."""
    if not plan.native_server:
        raise StateError("Missing native server reference")
    executable = Path(plan.native_server)
    digest = plan.native_server_sha256
    if plan.native_version and plan.native_artifacts:
        record = read_record(executable.parent.parent / MANIFEST)
        if record.identity != runtime_identity(plan, plan.native_version):
            raise StateError(f"Native runtime identity changed: {executable}")
        digest = record.digest
    if digest and file_hash(executable) != digest:
        raise StateError(f"Recorded native server changed: {executable}")
    return probe_server(runner, executable, plan.acceleration)

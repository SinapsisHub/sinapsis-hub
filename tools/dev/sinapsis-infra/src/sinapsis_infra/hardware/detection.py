"""Host and execution-target detection without installing anything."""

import csv
import hashlib
import json
import platform
import re
import shutil
import sys
from pathlib import Path
from typing import cast

from sinapsis.logging import sinapsis_logger

from sinapsis_infra.core.commands import Runner, checked, probe
from sinapsis_infra.core.constants import DOCKER, MIN_PYTHON, NVCC, NVIDIA_SMI, UV
from sinapsis_infra.core.errors import CompatibilityError, InfraError
from sinapsis_infra.core.models import GPU, DockerTarget, Host, PythonRuntime, Target

PYTHON_PROBE = (
    "import json,platform,sys,sysconfig; "
    "print(json.dumps(dict(version=platform.python_version(), "
    "executable=sys.executable, system=platform.system(), machine=platform.machine(), "
    "abi=sysconfig.get_config_var('SOABI') or '', cpu_ok=sum(range(10))==45, "
    "isolated=sys.prefix!=sys.base_prefix)))"
)


def normalize_arch(value: str) -> str:
    """Map common CPU architecture aliases to OCI architecture names."""
    aliases = {"x86_64": "amd64", "x64": "amd64", "aarch64": "arm64"}
    return aliases.get(value.lower(), value.lower())


def normalize_os(value: str) -> str:
    """Map platform.system values to internal OS names."""
    return {"darwin": "macos", "win32": "windows"}.get(value.lower(), value.lower())


def json_object(raw: str) -> dict[str, object]:
    """Decode an external JSON object, rejecting other shapes."""
    try:
        data: object = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise InfraError("External command returned invalid JSON") from exc
    if not isinstance(data, dict) or not all(isinstance(k, str) for k in cast(dict[object, object], data)):
        raise InfraError("External command did not return a JSON object")
    return cast(dict[str, object], data)


def text_field(data: dict[str, object], key: str) -> str:
    """Extract a required string from untrusted JSON."""
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise InfraError(f"Missing or invalid external JSON field: {key}")
    return value


def nvidia_executable() -> str | None:
    """Locate NVIDIA SMI, including WSL and Windows driver locations."""
    executable = shutil.which(NVIDIA_SMI)
    if not executable and Path("/usr/lib/wsl/lib/nvidia-smi").is_file():
        executable = "/usr/lib/wsl/lib/nvidia-smi"
    if not executable and sys.platform == "win32":
        for candidate in (
            Path(r"C:\Windows\System32\nvidia-smi.exe"),
            Path(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"),
        ):
            if candidate.is_file():
                return str(candidate)
    return executable


def detect_nvidia(runner: Runner, prefix: tuple[str, ...] = ()) -> tuple[GPU, ...]:
    """Report NVIDIA devices visible to the selected execution target."""
    executable = NVIDIA_SMI if prefix else nvidia_executable()
    if not executable:
        return ()
    output = probe(
        runner, (*prefix, executable, "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader")
    )
    if output is None:
        output = probe(runner, (*prefix, executable, "--query-gpu=name,driver_version", "--format=csv,noheader"))
        return tuple(
            GPU(row[0].strip(), "nvidia", driver_version=row[1].strip())
            for row in csv.reader((output or "").splitlines())
            if len(row) == 2
        )
    return tuple(
        GPU(row[0].strip(), "nvidia", row[1].strip(), row[2].strip())
        for row in csv.reader(output.splitlines())
        if len(row) == 3
    )


def parse_cuda_version(text: str, *, toolkit: bool = False) -> str | None:
    """Extract the numeric CUDA version from driver or compiler output."""
    pattern = r"release\s+(\d+\.\d+)" if toolkit else r"CUDA Version:\s*(\d+\.\d+)"
    match = re.search(pattern, text)
    return match.group(1) if match else None


def detect_driver_cuda(runner: Runner, prefix: tuple[str, ...] = ()) -> str | None:
    """Read the driver-reported maximum CUDA version, not the installed toolkit."""
    executable = NVIDIA_SMI if prefix else nvidia_executable()
    return parse_cuda_version(probe(runner, (*prefix, executable)) or "") if executable else None


def detect_toolkit_cuda(runner: Runner) -> str | None:
    """Read the compiler that native builds will actually invoke on PATH."""
    return parse_cuda_version(probe(runner, (NVCC, "--version")) or "", toolkit=True) if shutil.which(NVCC) else None


def detect_other_gpus(runner: Runner, os_name: str) -> tuple[GPU, ...]:
    """Report AMD and Intel display controllers as hints, not verified compute devices."""
    if os_name == "linux" and shutil.which("lspci"):
        output = probe(runner, ("lspci", "-nn")) or ""
        display_labels = ("vga", "3d controller", "display controller")
        names = [line for line in output.splitlines() if any(label in line.lower() for label in display_labels)]
    elif os_name == "windows" and shutil.which("powershell"):
        output = (
            probe(
                runner,
                (
                    "powershell",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    "(Get-CimInstance Win32_VideoController).Name",
                ),
            )
            or ""
        )
        names = output.splitlines()
    else:
        return ()
    devices: list[GPU] = []
    for name in names:
        lower = name.lower()
        if any(label in lower for label in ("amd", "radeon", "advanced micro devices", "[1002:")):
            devices.append(GPU(name.strip(), "amd"))
        elif "intel" in lower or "[8086:" in lower:
            devices.append(GPU(name.strip(), "intel"))
    return tuple(devices)


def detect_host(runner: Runner) -> Host:
    """Discover OS, architecture, NVIDIA devices and native Apple hardware."""
    target = Target(normalize_os(platform.system()), normalize_arch(platform.machine()))
    native = target.architecture
    rosetta = False
    gpus = detect_nvidia(runner) + detect_other_gpus(runner, target.os)
    if target.os == "macos":
        rosetta = probe(runner, ("sysctl", "-n", "sysctl.proc_translated")) == "1"
        if native == "arm64" or probe(runner, ("sysctl", "-n", "hw.optional.arm64")) == "1":
            native = "arm64"
            gpus += (GPU("Apple Silicon integrated GPU", "apple"),)
    return Host(
        target,
        native,
        platform.python_version(),
        gpus,
        probe(runner, (UV, "--version")) if shutil.which(UV) else None,
        shutil.which(DOCKER) is not None,
        rosetta,
        detect_driver_cuda(runner) if any(g.vendor == "nvidia" for g in gpus) else None,
        detect_toolkit_cuda(runner),
    )


def detect_docker(runner: Runner) -> DockerTarget:
    """Query the daemon instead of guessing its platform from the host."""
    context = checked(runner, (DOCKER, "context", "show"))
    data = json_object(checked(runner, (DOCKER, "info", "--format", "{{json .}}")))
    target = Target(normalize_os(text_field(data, "OSType")), normalize_arch(text_field(data, "Architecture")))
    if target.os != "linux":
        raise CompatibilityError("Use Linux containers; Windows containers are not supported.")
    return DockerTarget(target, text_field(data, "ID"), context)


def resolve_python(runner: Runner, requested: str) -> PythonRuntime:
    """Locate an installed interpreter without downloading or changing it."""
    executable = checked(
        runner, (UV, "--no-config", "python", "find", "--no-project", "--no-python-downloads", "--system", requested)
    )
    data = json_object(checked(runner, (executable, "-I", "-c", PYTHON_PROBE)))
    path = Path(text_field(data, "executable")).resolve()
    try:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as exc:
        raise InfraError(f"Cannot fingerprint interpreter {path}: {exc}") from exc
    return PythonRuntime(
        str(path),
        text_field(data, "version"),
        Target(normalize_os(text_field(data, "system")), normalize_arch(text_field(data, "machine"))),
        digest,
        text_field(data, "abi"),
    )


def enforce_python_floor() -> None:
    """Reject unsupported CLI interpreters before doing any work."""
    if sys.version_info[:2] < MIN_PYTHON:
        raise CompatibilityError("sinx-infra requires Python 3.13 or newer.")

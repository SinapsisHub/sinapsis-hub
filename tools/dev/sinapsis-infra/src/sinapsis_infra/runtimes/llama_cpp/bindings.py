"""Install hardware-specific llama.cpp bindings into the invoking virtual environment."""

import sys
import urllib.request
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from urllib.parse import unquote, urljoin, urlsplit

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.tags import sys_tags
from packaging.utils import InvalidWheelFilename, parse_wheel_filename
from packaging.version import Version

from sinapsis.logging import sinapsis_logger

from sinapsis_infra.core.commands import Runner, checked
from sinapsis_infra.core.constants import BUILD_TIMEOUT, PYPI_INDEX, UV
from sinapsis_infra.hardware.cuda import CudaPolicy, candidates, compute_architectures
from sinapsis_infra.core.errors import CompatibilityError, InfraError
from sinapsis_infra.core.models import Acceleration, Backend, Capability, Host, ProvisionRequest
from sinapsis_infra.runtimes.llama_cpp.provider import LLAMA_INDEX, llama_options
from sinapsis_infra.runtimes.llama_cpp.verification import bindings_probe
from sinapsis_infra.runtimes.environment import ensure_unmanaged_environment

PACKAGE = Capability.LLAMA_CPP.value
MINIMUM = SpecifierSet(">=0.3.36,<0.4")
RELEASES = "https://github.com/abetlen/llama-cpp-python/releases/download/"


@dataclass(frozen=True, slots=True)
class BindingCandidate:
    """One upstream wheel index or explicitly permitted source build."""

    acceleration: Acceleration
    index: str | None
    options: tuple[str, ...] = ()
    cuda_version: str | None = None


def source_options(
    family: Acceleration, policy: CudaPolicy | None = None, architectures: tuple[str, ...] = ()
) -> tuple[str, ...]:
    """Reuse provider settings and disable unrelated source backends."""
    options = llama_options(family, True, policy, architectures)
    for flag, enabled in (
        ("GGML_HIP", family == Acceleration.ROCM),
        ("GGML_VULKAN", family == Acceleration.VULKAN),
        ("GGML_SYCL", False),
        ("GGML_RPC", False),
    ):
        options += ("--config-settings-package", f"{PACKAGE}:cmake.define.{flag}={'ON' if enabled else 'OFF'}")
    return options


def binding_candidates(
    host: Host,
    acceleration: Acceleration,
    cuda_version: str = "auto",
    *,
    allow_source: bool = False,
    from_source: bool = False,
    allow_cpu_fallback: bool = False,
) -> tuple[BindingCandidate, ...]:
    """Use the shared CUDA policy; never silently switch explicit accelerators."""
    if acceleration == Acceleration.METAL:
        acceleration = Acceleration.APPLE
    if cuda_version != "auto" and acceleration not in (Acceleration.AUTO, Acceleration.CUDA):
        raise CompatibilityError("--cuda-version requires CUDA acceleration.")
    if cuda_version != "auto" and allow_cpu_fallback:
        raise CompatibilityError("An explicit CUDA version cannot fall back to CPU.")
    if host.target.os not in ("linux", "windows", "macos"):
        raise CompatibilityError(f"Unsupported platform: {host.target.platform}.")
    if from_source:
        allow_source = True
    vendors = {gpu.vendor for gpu in host.gpus}
    target = host.target
    apple = target.os == "macos" and target.architecture == "arm64" and "apple" in vendors
    nvidia = target.os in ("linux", "windows") and "nvidia" in vendors
    amd = target.os == "linux" and "amd" in vendors
    vulkan = target.os in ("linux", "windows") and bool(vendors & {"amd", "intel", "nvidia"})
    available = {Acceleration.CPU}
    if apple:
        available.add(Acceleration.APPLE)
    if nvidia:
        available.add(Acceleration.CUDA)
    if amd:
        available.add(Acceleration.ROCM)
    if vulkan:
        available.add(Acceleration.VULKAN)
    if cuda_version != "auto":
        acceleration = Acceleration.CUDA
    if acceleration == Acceleration.AUTO:
        order = [
            a for a in (Acceleration.CUDA, Acceleration.APPLE, Acceleration.ROCM, Acceleration.VULKAN) if a in available
        ]
        if not order or allow_cpu_fallback:
            order.append(Acceleration.CPU)
    else:
        if acceleration not in available:
            raise CompatibilityError(f"{acceleration} is not available on {target.platform}.")
        order = [acceleration]
    result: list[BindingCandidate] = []
    for family in order:
        if family == Acceleration.CUDA:
            request = ProvisionRequest(
                backend=Backend.VENV, acceleration=family, cuda_version=cuda_version, allow_source_build=allow_source
            )
            try:
                policies = candidates(host, (Capability.LLAMA_CPP,), request, Backend.VENV)
                architectures = compute_architectures(host)
            except CompatibilityError:
                if acceleration != Acceleration.AUTO:
                    raise
                sinapsis_logger.warning("No compatible curated CUDA family")
                continue
            for policy in policies:
                if policy.llama_wheel and not from_source and target.architecture == "amd64":
                    result.append(BindingCandidate(family, policy.variant, cuda_version=policy.version))
            if allow_source:
                for policy in policies:
                    if host.toolkit_cuda == policy.version:
                        result.append(
                            BindingCandidate(
                                family, None, source_options(family, policy, architectures), policy.version
                            )
                        )
            continue
        if not from_source and family in (Acceleration.APPLE, Acceleration.CPU):
            result.append(BindingCandidate(family, "metal" if apple and family == Acceleration.APPLE else "cpu"))
        if allow_source:
            result.append(BindingCandidate(family, None, source_options(family)))
    if not result:
        raise CompatibilityError(
            "No compatible binding candidate. Check your driver/toolkit or use "
            "--allow-source-build, --allow-cpu-fallback or --acceleration cpu."
        )
    return tuple(result)


class WheelLinks(HTMLParser):
    """Collect wheel URLs from the upstream simple index."""

    def __init__(self, base: str) -> None:
        super().__init__()
        self.base = base
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Collect only non-yanked links."""
        fields = dict(attrs)
        href = fields.get("href")
        if tag == "a" and href and "data-yanked" not in fields:
            self.links.append(urljoin(self.base, href))


def matching_wheels(links: list[str], requirement: SpecifierSet, index: str) -> tuple[str, ...]:
    """Check origin, release variant, PEP 440 version and actual interpreter tags."""
    tags = {tag: rank for rank, tag in enumerate(sys_tags())}
    matches: list[tuple[Version, int, str]] = []
    for link in set(links):
        parts = urlsplit(link)
        if not link.startswith(RELEASES) or parts.query or not parts.path.endswith(".whl"):
            continue
        release = parts.path.split("/")[-2]
        try:
            name, version, _, wheel_tags = parse_wheel_filename(unquote(parts.path.split("/")[-1]))
        except InvalidWheelFilename:
            continue
        if (
            name != PACKAGE
            or not requirement.contains(version)
            or version not in MINIMUM
            or release not in ({f"v{version}", f"v{version}-cpu"} if index == "cpu" else {f"v{version}-{index}"})
        ):
            continue
        ranks = [tags[tag] for tag in wheel_tags if tag in tags]
        if ranks:
            matches.append((version, -min(ranks), link))
    return tuple(item[2] for item in sorted(matches, reverse=True))


def discover_wheels(index: str, requirement: SpecifierSet) -> tuple[str, ...]:
    """Discover official wheels and retain the known CUDA 13.0 release fallback."""
    base = f"{LLAMA_INDEX}/{index}/{PACKAGE}/"
    parser = WheelLinks(base)
    try:
        request = urllib.request.Request(base, headers={"User-Agent": "sinapsis-infra"})
        with urllib.request.urlopen(request, timeout=30) as response:
            parser.feed(response.read(8_000_000).decode("utf-8"))
    except (OSError, ValueError) as exc:
        sinapsis_logger.warning("Cannot read {}: {}", base, exc)
    if index == "cu130":
        for tag in ("manylinux_2_35_x86_64", "win_amd64"):
            parser.links.append(f"{RELEASES}v0.3.37-cu130/llama_cpp_python-0.3.37-py3-none-{tag}.whl")
    return matching_wheels(parser.links, requirement, index)


def install_command(candidate: BindingCandidate, requirement: str) -> tuple[str, ...]:
    """Target this interpreter; do not resolve against project-specific wheel sources."""
    base = (
        UV,
        "--no-config",
        "--no-cache",
        "pip",
        "install",
        "--python",
        sys.executable,
        "--no-sources",
        "--default-index",
        PYPI_INDEX,
        "--reinstall-package",
        PACKAGE,
    )
    if candidate.index:
        return (*base, "--only-binary", PACKAGE, requirement)
    return (*base, *candidate.options, requirement)


def install_bindings(
    runner: Runner,
    host: Host,
    *,
    acceleration: Acceleration = Acceleration.AUTO,
    cuda_version: str = "auto",
    version: str | None = None,
    allow_source: bool = False,
    from_source: bool = False,
    allow_cpu_fallback: bool = False,
    require_gpu: bool = False,
    dry_run: bool = False,
) -> dict[str, object]:
    """Resolve and optionally install; report capability smoke tests, not model inference."""
    try:
        requested = SpecifierSet(f"=={version}" if version else str(MINIMUM))
    except InvalidSpecifier as exc:
        raise CompatibilityError("--bindings-version requires a valid exact version.") from exc
    if version:
        try:
            pinned = Version(version)
        except ValueError as exc:
            raise CompatibilityError("--bindings-version requires a valid exact version.") from exc
        if pinned not in MINIMUM:
            raise CompatibilityError(f"Bindings version must satisfy {MINIMUM}.")
    plans = binding_candidates(
        host,
        acceleration,
        cuda_version,
        allow_source=allow_source,
        from_source=from_source,
        allow_cpu_fallback=allow_cpu_fallback,
    )
    if require_gpu:
        plans = tuple(plan for plan in plans if plan.acceleration != Acceleration.CPU)
        if not plans:
            raise CompatibilityError("GPU acceleration required, but no candidate is available.")
    if dry_run:
        return {
            "python": sys.executable,
            "requirement": PACKAGE + str(requested),
            "candidates": [asdict(plan) for plan in plans],
            "dry_run": True,
        }
    ensure_unmanaged_environment()
    if not host.uv_version:
        raise CompatibilityError("Install uv and ensure it is on PATH.")
    for plan in plans:
        requirements = discover_wheels(plan.index, requested)[:3] if plan.index else (PACKAGE + str(requested),)
        if not requirements:
            sinapsis_logger.warning("No compatible wheels found at {}", plan.index)
        for requirement in requirements:
            sinapsis_logger.info("Trying {}: {}", plan.acceleration, requirement)
            try:
                checked(runner, install_command(plan, requirement), timeout=BUILD_TIMEOUT, live=True)
                code = bindings_probe(plan.acceleration)
                installed = checked(runner, (sys.executable, "-I", "-c", code), timeout=120)
                if not requested.contains(installed.splitlines()[-1].strip()):
                    raise CompatibilityError("Installed bindings version did not satisfy the request.")
                checked(runner, (UV, "--no-config", "pip", "check", "--python", sys.executable))
            except (InfraError, ValueError, IndexError) as exc:
                sinapsis_logger.warning("Candidate failed: {}", exc)
                continue
            return {
                "python": sys.executable,
                "candidate": asdict(plan),
                "version": installed,
                "verification": "import-and-offload-capability",
                "artifact": requirement,
            }
    raise CompatibilityError(
        "All binding candidates failed. The environment may contain the last "
        "attempted build; use a clean venv before retrying. No model was tested."
    )

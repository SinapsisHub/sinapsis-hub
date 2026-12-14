"""Resolve target, capabilities and locked infrastructure before provisioning."""

import hashlib
from packaging.specifiers import SpecifierSet
import re
from dataclasses import replace
from pathlib import Path
from typing import cast

from packaging.utils import canonicalize_name

from sinapsis.logging import sinapsis_logger

from sinapsis_infra.core.commands import Runner, checked
from sinapsis_infra.core.constants import (
    AUTO,
    BUILD_TIMEOUT,
    DOCKER,
    MIN_PYTHON,
    PYTHON_IMAGE,
    RESOLVE_TIMEOUT,
    UV,
    UV_IMAGE,
)
from sinapsis_infra.hardware.detection import (
    detect_docker,
    detect_driver_cuda,
    detect_host,
    detect_nvidia,
    json_object,
    resolve_python,
    text_field,
)
from sinapsis_infra.hardware.cuda import CudaPolicy, candidates, compute_architectures, policy_for, version_parts
from sinapsis_infra.core.errors import CommandError, CompatibilityError, InfraError
from sinapsis_infra.core.models import (
    Acceleration,
    Backend,
    Capability,
    DockerTarget,
    Host,
    ProvisionPlan,
    ProvisionRequest,
)

from sinapsis_infra.runtimes.llama_cpp.cache import find_server, install_path
from sinapsis_infra.runtimes.llama_cpp.native import resolve_native
from sinapsis_infra.runtimes.providers import (
    CUDA_ONLY,
    GPU_CAPABILITIES,
    choose_acceleration,
    expand_capabilities,
    provider_spec,
)
from sinapsis_infra.runtimes.spec import ProviderSpec, incompatible
from sinapsis_infra.provisioning.recipes import FOUNDATION, docker_recipe
from sinapsis_infra.provisioning.resolution import (
    combine_requirements,
    constraint_text,
    lock_entries,
    lock_requirements,
    locked_versions,
    metadata_catalog,
    package_requirements,
    parse_requirement,
    selected_requirements,
)
from sinapsis_infra.projects.metadata import PackageMetadata
from sinapsis_infra.projects.editable import resolve_editable
from sinapsis_infra.provisioning.project_lock import resolve_project_lock
from sinapsis_infra.provisioning.indexes import registry_options
from sinapsis_infra.projects.examples import read_document

DOCKER_RECIPE = FOUNDATION
VENV_COMMAND = (UV, "--no-config", "venv", "--no-project", "--no-python-downloads", "--python")


def python_parts(version: str) -> tuple[int, ...]:
    """Validate a numeric Python major/minor or patch version."""
    if not re.fullmatch(r"[0-9]+\.[0-9]+(?:\.[0-9]+)?", version):
        raise CompatibilityError("Python must be specified as major.minor or major.minor.patch.")
    parts = tuple(int(part) for part in version.split("."))
    if parts[:2] < MIN_PYTHON or parts[0] != 3:
        raise CompatibilityError("Only Python 3.13 or newer Python 3 releases are supported.")
    return parts


def validate_request(request: ProvisionRequest) -> None:
    """Reject unsupported options explicitly rather than silently ignoring them."""
    python_parts(request.python)
    if request.cuda_version != AUTO:
        policy_for(request.cuda_version)
        if request.acceleration not in (Acceleration.AUTO, Acceleration.CUDA):
            raise incompatible("--cuda-version requires CUDA acceleration.")
    if request.acceleration in (Acceleration.ROCM, Acceleration.VULKAN):
        raise incompatible(f"{request.acceleration} is outside the supported initial acceleration matrix.")
    if request.base_only and not (request.packages or request.example_requirements):
        raise CompatibilityError("--base-only is only meaningful with --sinapsis-packages.")
    if request.editable_path and (
        request.backend == Backend.DOCKER
        or Backend.VENV not in request.supported_backends
        or request.base_only
        or not request.packages_auto
    ):
        raise CompatibilityError("--editable requires a venv, metadata discovery and a non-base example.")
    if request.no_build and request.allow_source_build:
        raise CompatibilityError("--no-build and --allow-source-build are mutually exclusive.")


def resolve_image(runner: Runner, reference: str, target: DockerTarget) -> str:
    """Resolve an upstream OCI index to one architecture-specific immutable digest."""
    raw = checked(
        runner,
        (DOCKER, "buildx", "imagetools", "inspect", "--format", "{{json .Manifest}}", reference),
        timeout=RESOLVE_TIMEOUT,
    )
    data = json_object(raw)
    manifests = data.get("manifests")
    if isinstance(manifests, list):
        candidates: list[str] = []
        for item in cast(list[object], manifests):
            if not isinstance(item, dict):
                continue
            entry = cast(dict[str, object], item)
            platform = entry.get("platform")
            if not isinstance(platform, dict):
                continue
            fields = cast(dict[str, object], platform)
            if (fields.get("os"), fields.get("architecture")) == (target.target.os, target.target.architecture):
                candidates.append(text_field(entry, "digest"))
        if len(set(candidates)) != 1:
            raise CompatibilityError(f"No unambiguous {target.target.platform} image for {reference}.")
        digest = candidates[0]
    else:
        # A single-image manifest needs an explicit architecture check.
        image = json_object(
            checked(
                runner,
                (DOCKER, "buildx", "imagetools", "inspect", "--format", "{{json .Image}}", reference),
                timeout=RESOLVE_TIMEOUT,
            )
        )
        if (image.get("os"), image.get("architecture")) != (target.target.os, target.target.architecture):
            raise CompatibilityError(f"Image {reference} does not support {target.target.platform}.")
        digest = text_field(data, "digest")
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", digest):
        raise InfraError(f"Invalid OCI manifest digest for {reference}")
    repository = reference.rsplit(":", 1)[0]
    return f"{repository}@{digest}"


def plan_docker(runner: Runner, request: ProvisionRequest) -> ProvisionPlan:
    """Resolve pinned Python and uv images for the Docker daemon platform."""
    target = detect_docker(runner)
    if target.target.architecture not in ("amd64", "arm64"):
        raise CompatibilityError(f"Unsupported Docker architecture: {target.target.architecture}")
    python_image = resolve_image(runner, f"{PYTHON_IMAGE}:{request.python}-slim-trixie", target)
    uv_image = resolve_image(runner, UV_IMAGE, target)
    return ProvisionPlan(
        Backend.DOCKER,
        Acceleration.CPU,
        target.target,
        request.python,
        UV_IMAGE.rsplit(":", 1)[1],
        hashlib.sha256(DOCKER_RECIPE.encode()).hexdigest(),
        python_image=python_image,
        uv_image=uv_image,
    )


def plan_venv(runner: Runner, request: ProvisionRequest) -> ProvisionPlan:
    """Resolve a native environment using an installed Python interpreter."""
    uv = checked(runner, (UV, "--version"))
    interpreter = resolve_python(runner, request.python)
    parts = python_parts(request.python)
    if python_parts(interpreter.version)[: len(parts)] != parts:
        raise CompatibilityError(f"Found Python {interpreter.version}, requested {request.python}.")
    if interpreter.target.architecture not in ("amd64", "arm64"):
        raise CompatibilityError(f"Unsupported native architecture: {interpreter.target.architecture}")
    if interpreter.target.os not in ("linux", "windows", "macos"):
        raise CompatibilityError(f"Unsupported native OS: {interpreter.target.os}")
    return ProvisionPlan(
        Backend.VENV,
        Acceleration.CPU,
        interpreter.target,
        interpreter.version,
        uv,
        hashlib.sha256(" ".join(VENV_COMMAND).encode()).hexdigest(),
        interpreter=interpreter,
    )


def detected_capabilities(lock: str) -> tuple[Capability, ...]:
    """Discover ordinary Python dependencies requiring special provider selection."""
    return capabilities_for_names(set(locked_versions(lock)))


def capabilities_for_names(names: set[str]) -> tuple[Capability, ...]:
    """Select providers for known Python distribution names."""
    values = {
        Capability.TORCH: {"torch", "torchvision", "torchaudio"},
        Capability.TRT: {"tensorrt", "tensorrt-cu12", "tensorrt-cu13"},
        Capability.TORCH_TRT: {"torch-tensorrt"},
        Capability.LLAMA_CPP: {"llama-cpp-python"},
        Capability.ONNX: {"onnxruntime"},
        Capability.ONNX_GPU: {"onnxruntime-gpu"},
    }
    return tuple(cap for cap, packages in values.items() if names & packages)


def validate_lock(lock: str, spec: ProviderSpec, acceleration: Acceleration, cuda_version: str | None = None) -> None:
    """Reject conflicting GPU families and unexpectedly selected CPU/GPU variants."""
    versions = locked_versions(lock)
    unsupported = {"vllm", "tensorrt-llm", "unsloth", "flash-attn", "tensorflow", "tensorflow-cpu"} & set(versions)
    if unsupported:
        raise incompatible(f"Unsupported local compute stack: {', '.join(sorted(unsupported))}.")
    cuda = policy_for(cuda_version) if acceleration == Acceleration.CUDA else None
    if cuda:
        for name, version in versions.items():
            family = re.search(r"-cu(\d+)(?:-|$)", name)
            if family and name.startswith(("nvidia-", "tensorrt-")) and int(family.group(1)) != cuda.major:
                raise incompatible(f"{name} conflicts with selected CUDA {cuda.version}.")
            if name in ("nvidia-cuda-runtime", f"nvidia-cuda-runtime-cu{cuda.major}") and version_parts(
                ".".join(version.split(".")[:2])
            ) != version_parts(cuda.version):
                raise incompatible(f"{name} {version} conflicts with selected CUDA {cuda.version}.")
            if cuda.major != 13 and name in ("nvidia-cuda-runtime", "nvidia-cublas"):
                raise incompatible(f"Unexpected CUDA 13 package {name} in CUDA {cuda.version} environment.")
    if Capability.TORCH in spec.capabilities and "torch" in versions:
        version = versions["torch"]
        if cuda and not version.endswith(f"+{cuda.variant}"):
            raise incompatible(f"Expected CUDA {cuda.version} PyTorch, resolved {version}.")
        if acceleration != Acceleration.CUDA and "+cu" in version:
            raise incompatible(f"Unexpected CUDA PyTorch wheel {version} for {acceleration}.")
    if cuda and "torch-tensorrt" in versions and not versions["torch-tensorrt"].endswith(f"+{cuda.variant}"):
        raise incompatible(f"Torch-TensorRT wheel does not match CUDA {cuda.version}.")
    if acceleration != Acceleration.CUDA and any(name.startswith("nvidia-") for name in versions):
        raise incompatible("CUDA runtime packages were resolved for a non-CUDA environment.")


def compile_profile(
    runner: Runner, plan: ProvisionPlan, request: ProvisionRequest, spec: ProviderSpec, packages: tuple[str, ...]
) -> tuple[ProvisionPlan, ProviderSpec, str]:
    """Try the prebuilt binding first; permit source compilation only by policy."""
    interpreter = plan.interpreter.executable if plan.interpreter else None

    def compile_spec(selected: ProviderSpec) -> tuple[ProvisionPlan, str]:
        if request.project_file:
            manifest, native_lock, exported = resolve_project_lock(runner, plan, request, selected, packages)
            repository = canonicalize_name(read_document(Path(request.project_file))["project"]["name"])
            return replace(
                plan,
                project_manifest=manifest,
                project_lock=native_lock,
                image_repository=repository if plan.backend == Backend.DOCKER else None,
            ), exported
        lock = lock_requirements(
            runner,
            (*selected.requirements, *packages),
            selected,
            plan.python,
            plan.target,
            interpreter=interpreter,
            editable=plan.editable,
            request=request,
        )
        return plan, lock

    try:
        resolved, lock = compile_spec(spec)
    except CompatibilityError as exc:
        if Capability.LLAMA_CPP not in spec.capabilities or not request.allow_source_build or spec.llama_source:
            raise
        sinapsis_logger.warning(
            "Wheel resolution failed ({}); retrying with explicitly permitted llama.cpp source build.", exc
        )
        spec = provider_spec(
            spec.capabilities,
            plan.acceleration,
            plan.target,
            llama_source=True,
            cuda_version=plan.cuda_version,
            architectures=plan.cuda_architectures,
        )
        resolved, lock = compile_spec(spec)
    return resolved, spec, lock


def declarations_for(packages: tuple[str, ...], lock: str, catalog: dict[str, PackageMetadata]) -> tuple[str, ...]:
    """Include locally described transitive dependencies and their selected extras."""
    discovered = tuple(
        str(entry).split(";", 1)[0] for entry in lock_entries(lock) if canonicalize_name(entry.name) in catalog
    )
    return tuple(dict.fromkeys((*packages, *discovered)))


def target_cuda_host(runner: Runner, plan: ProvisionPlan, host: Host) -> Host:
    """Probe NVIDIA hardware inside the actual Docker daemon, not its client."""
    if plan.backend != Backend.DOCKER:
        return host
    if not plan.python_image:
        raise CompatibilityError("Missing Docker foundation for GPU discovery.")
    if runner.run((DOCKER, "image", "inspect", plan.python_image)).returncode:
        checked(runner, (DOCKER, "pull", "--platform", plan.target.platform, plan.python_image), timeout=BUILD_TIMEOUT)
    prefix = (
        DOCKER,
        "run",
        "--rm",
        "--pull=never",
        "--network=none",
        "--platform",
        plan.target.platform,
        "--gpus",
        "all",
        plan.python_image,
    )
    return replace(
        host, gpus=detect_nvidia(runner, prefix), driver_cuda=detect_driver_cuda(runner, prefix), toolkit_cuda=None
    )


def resolve_cuda_candidate(
    runner: Runner,
    plan: ProvisionPlan,
    request: ProvisionRequest,
    host: Host,
    deps: tuple[Capability, ...],
    packages: tuple[str, ...],
    policy: CudaPolicy,
    *,
    source_allowed: bool,
) -> tuple[ProvisionPlan, ProviderSpec, str]:
    """Resolve one candidate, including its exact binary/toolchain inputs."""
    candidate = replace(plan, cuda_version=policy.version, cuda_architectures=compute_architectures(host))
    source = Capability.LLAMA_CPP in deps and not policy.llama_wheel
    if source and not source_allowed:
        raise incompatible("No curated prebuilt llama binding for this family.")
    attempt = replace(request, allow_source_build=source_allowed)
    spec = provider_spec(
        deps,
        candidate.acceleration,
        candidate.target,
        llama_source=source,
        cuda_version=policy.version,
        architectures=candidate.cuda_architectures,
    )
    candidate, spec, lock = compile_profile(runner, candidate, attempt, spec, packages)
    # A preliminary discovery lock can contain providers not yet configured. Resolve
    # those explicitly at the next fixed-point iteration before enforcing variants.
    if not set(detected_capabilities(lock)) - set(spec.capabilities):
        validate_lock(lock, spec, candidate.acceleration, policy.version)
    artifacts = (
        resolve_native(request.llama_version, candidate.target, candidate.acceleration, source_allowed, policy.version)
        if Capability.LLAMA_SERVER in deps
        else ()
    )
    needs_toolkit = spec.cuda_toolkit or any(artifact.source for artifact in artifacts)
    if candidate.backend == Backend.VENV and needs_toolkit and host.toolkit_cuda != policy.version:
        raise incompatible(
            f"Native source builds need CUDA {policy.version} nvcc on PATH; found {host.toolkit_cuda or 'none'}."
        )
    image = (
        resolve_image(runner, policy.development_image, detect_docker(runner))
        if candidate.backend == Backend.DOCKER and needs_toolkit
        else None
    )
    return replace(candidate, native_artifacts=artifacts, cuda_image=image), spec, lock


def reuse_cuda_server(
    runner: Runner,
    plan: ProvisionPlan,
    request: ProvisionRequest,
    host: Host,
    deps: tuple[Capability, ...],
    packages: tuple[str, ...],
    eligible: tuple[CudaPolicy, ...],
) -> tuple[ProvisionPlan, ProviderSpec, str] | None:
    """Reuse native binaries before release lookup or source-build checks."""
    if deps != (Capability.LLAMA_SERVER,) or packages:
        return None
    architectures = compute_architectures(host)
    server = find_server(
        runner, request, plan.target, plan.acceleration, tuple(policy.version for policy in eligible), architectures
    )
    if server is None:
        return None
    # A standalone service needs no Python CUDA wheels when its own runtime works.
    candidate = replace(
        plan,
        cuda_version=server.cuda_version or eligible[0].version,
        cuda_architectures=architectures,
        native_server=str(server.executable),
        native_server_sha256=server.sha256,
    )
    return candidate, ProviderSpec(capabilities=deps), ""


def resolve_cuda_profile(
    runner: Runner,
    plan: ProvisionPlan,
    request: ProvisionRequest,
    host: Host,
    deps: tuple[Capability, ...],
    packages: tuple[str, ...],
) -> tuple[ProvisionPlan, ProviderSpec, str]:
    """Prefer compatible prebuilt distributions, then permitted source builds."""
    eligible = candidates(host, deps, request, plan.backend)
    if plan.backend == Backend.VENV and Capability.LLAMA_SERVER in deps:
        reused = reuse_cuda_server(runner, plan, request, host, deps, packages, eligible)
        if reused is not None:
            return reused
    failures: list[str] = []
    passes = (
        (False, True)
        if request.allow_source_build and set(deps) & {Capability.LLAMA_CPP, Capability.LLAMA_SERVER}
        else (False,)
    )
    for source_allowed in passes:
        for policy in eligible:
            try:
                result = resolve_cuda_candidate(
                    runner, plan, request, host, deps, packages, policy, source_allowed=source_allowed
                )
                sinapsis_logger.info(
                    "Selected CUDA {}; GPU architectures: {}", policy.version, result[0].cuda_architectures
                )
                return result
            except (CompatibilityError, CommandError) as exc:
                label = f"CUDA {policy.version} ({'source permitted' if source_allowed else 'prebuilt'})"
                sinapsis_logger.warning("{} rejected: {}", label, exc)
                failures.append(f"{label}: {exc}")
    raise incompatible("No CUDA candidate resolved: " + "; ".join(failures))


def resolve_dependencies(
    runner: Runner,
    plan: ProvisionPlan,
    request: ProvisionRequest,
    host: Host,
    catalog: dict[str, PackageMetadata],
    packages: tuple[str, ...],
) -> tuple[ProvisionPlan, ProviderSpec, str]:
    """Resolve until known transitive infrastructure requirements reach a fixed point."""
    declarations = packages
    names = {canonicalize_name(parse_requirement(item).name) for item in packages}
    inferred = set(capabilities_for_names(names))
    if request.cuda_version != AUTO:
        request = replace(request, acceleration=Acceleration.CUDA)
    target_host: Host | None = None
    for _ in range(len(Capability) + len(catalog) + 2):
        requirements = selected_requirements(declarations, catalog) if request.packages_auto else ()
        deps, allowed = combine_requirements(request, requirements, plan.backend)
        deps = expand_capabilities(tuple(set(deps) | inferred))
        # Explicit Docker CUDA can target a remote daemon even if the CLI host has no GPU.
        if (
            target_host is None
            and plan.backend == Backend.DOCKER
            and (
                request.acceleration == Acceleration.CUDA
                or (
                    request.acceleration == Acceleration.AUTO
                    and (
                        bool(set(deps) & CUDA_ONLY)
                        or (bool(set(deps) & GPU_CAPABILITIES) and any(g.vendor == "nvidia" for g in host.gpus))
                    )
                )
            )
        ):
            target_host = target_cuda_host(runner, plan, host)
        observed = target_host or host
        if (
            target_host is not None
            and not any(g.vendor == "nvidia" for g in observed.gpus)
            and any(g.vendor == "nvidia" for g in host.gpus)
            and request.acceleration == Acceleration.AUTO
            and not request.allow_cpu_fallback
            and allowed != frozenset({Acceleration.CPU})
        ):
            raise incompatible(
                "NVIDIA GPU detected on host but not accessible in Docker. Check GPU passthrough or permit CPU fallback."
            )
        acceleration = choose_acceleration(
            request.acceleration, plan.backend, plan.target, observed, deps, allowed, request.allow_cpu_fallback
        )
        plan = replace(
            plan,
            acceleration=acceleration,
            cuda_version=None,
            cuda_architectures=(),
            cuda_image=None,
            native_artifacts=(),
            native_server=None,
            native_version=None,
            native_server_sha256=None,
        )
        if acceleration == Acceleration.CUDA:
            try:
                plan, spec, lock = resolve_cuda_profile(runner, plan, request, observed, deps, packages)
            except CompatibilityError:
                if request.acceleration != Acceleration.AUTO or not request.allow_cpu_fallback:
                    raise
                sinapsis_logger.warning("CUDA candidates exhausted; trying permitted CPU fallback.")
                acceleration = choose_acceleration(
                    Acceleration.CPU, plan.backend, plan.target, observed, deps, allowed, False
                )
                plan = replace(plan, acceleration=acceleration)
                plan, spec, lock = compile_profile(
                    runner, plan, request, provider_spec(deps, acceleration, plan.target), packages
                )
        else:
            plan, spec, lock = compile_profile(
                runner, plan, request, provider_spec(deps, acceleration, plan.target), packages
            )
        discovered = declarations_for(packages, lock, catalog) if request.packages_auto else packages
        new = set(detected_capabilities(lock)) - set(spec.capabilities)
        if not new and discovered == declarations:
            validate_lock(lock, spec, acceleration, plan.cuda_version)
            return plan, spec, lock
        inferred.update(new)
        declarations = discovered
    raise incompatible("Infrastructure dependency discovery did not converge.")


def base_profile(plan: ProvisionPlan) -> ProvisionPlan:
    """Project a complete plan onto the reusable infrastructure-only image."""
    base = replace(
        plan,
        packages=(),
        lock=plan.base_lock,
        base_lock="",
        editable=None,
        project_manifest=None,
        project_lock=None,
        image_repository=None,
    )
    return recipe_identity(base)


def recipe_identity(plan: ProvisionPlan) -> ProvisionPlan:
    """Include generated Docker instructions or native command policy in identity."""
    if plan.backend == Backend.DOCKER:
        base = base_profile(plan) if plan.packages else plan
        payload = docker_recipe(base) + (docker_recipe(plan, application=True) if plan.packages else "")
    else:
        # Changing provider/install policy must invalidate previous native profiles.
        payload = "native-v5 " + " ".join(VENV_COMMAND)
        if plan.project_lock is not None:
            payload += " uv-project-sync-v1"
    return replace(plan, recipe_sha256=hashlib.sha256(payload.encode()).hexdigest())


def finish_plan(
    runner: Runner,
    plan: ProvisionPlan,
    request: ProvisionRequest,
    spec: ProviderSpec,
    packages: tuple[str, ...],
    lock: str,
) -> ProvisionPlan:
    """Pin standalone artifacts, build toolchain and compatible base lock."""
    artifacts = plan.native_artifacts
    if plan.acceleration != Acceleration.CUDA and Capability.LLAMA_SERVER in spec.capabilities:
        server = find_server(runner, request, plan.target, plan.acceleration) if plan.backend == Backend.VENV else None
        if server is not None:
            plan = replace(plan, native_server=str(server.executable), native_server_sha256=server.sha256)
        else:
            artifacts = resolve_native(
                request.llama_version, plan.target, plan.acceleration, request.allow_source_build
            )
    source = any(artifact.source for artifact in artifacts)
    cuda_image = plan.cuda_image
    build = set(spec.build_packages)
    if source:
        build.update(("build-essential", "cmake", "ninja-build", "libcurl4-openssl-dev"))
    system = set(spec.system_packages)
    if source and plan.backend == Backend.DOCKER:
        system.add("libcurl4t64")
    base_lock = lock
    if packages:
        base_lock = lock_requirements(
            runner,
            spec.requirements,
            spec,
            plan.python,
            plan.target,
            constraints=constraint_text(lock),
            interpreter=plan.interpreter.executable if plan.interpreter else None,
            request=request,
        )
        if any(locked_versions(lock).get(name) != version for name, version in locked_versions(base_lock).items()):
            raise incompatible("Application lock cannot preserve the resolved infrastructure base.")
    result = replace(
        plan,
        capabilities=spec.capabilities,
        packages=packages,
        lock=lock,
        base_lock=base_lock if packages else "",
        uv_options=spec.uv_options,
        index_options=registry_options(request) if base_lock or (lock and plan.project_lock is None) else (),
        system_packages=tuple(sorted(system)),
        build_packages=tuple(sorted(build)),
        cuda_image=cuda_image,
        llama_source=spec.llama_source,
        native_artifacts=artifacts,
    )
    if result.backend == Backend.VENV and artifacts:
        result = replace(
            result, native_version=request.llama_version, native_server=str(install_path(result, request.llama_version))
        )
    if request.base_only:
        result = base_profile(result)
    return recipe_identity(result)


def resolve(runner: Runner, request: ProvisionRequest) -> ProvisionPlan:
    """Resolve explicit or locally inferred infrastructure and application dependencies."""
    validate_request(request)
    backend = request.backend
    if backend == Backend.AUTO:
        backend = Backend.VENV if Backend.VENV in request.supported_backends else Backend.DOCKER
    if backend not in request.supported_backends:
        raise CompatibilityError(f"Project does not support {backend}.")
    plan = plan_docker(runner, request) if backend == Backend.DOCKER else plan_venv(runner, request)
    if request.requires_python and not SpecifierSet(request.requires_python).contains(plan.python, prereleases=True):
        raise CompatibilityError(f"Python {plan.python} does not satisfy {request.requires_python}; select --python.")
    catalog = metadata_catalog(request.metadata_paths)
    packages = package_requirements(request, catalog)
    if request.editable_path:
        editable = resolve_editable(request.editable_path, packages)
        plan = replace(plan, editable=editable)
        sinapsis_logger.info("Using editable source for {}: {}", editable.name, editable.path)
    if packages:
        sinapsis_logger.info("Resolved application requirements: {}", ", ".join(packages))
    if (
        not packages
        and not request.dependencies
        and request.acceleration in (Acceleration.AUTO, Acceleration.CPU)
        and request.cuda_version == AUTO
        and ("any" in request.supported_accelerators or "cpu" in request.supported_accelerators)
    ):
        return recipe_identity(plan)
    host = detect_host(runner)
    plan, spec, lock = resolve_dependencies(runner, plan, request, host, catalog, packages)
    return finish_plan(runner, plan, request, spec, packages, lock)

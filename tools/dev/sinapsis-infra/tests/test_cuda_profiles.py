"""Hardware-aware CUDA selection, provider propagation and fallback regressions."""

from dataclasses import asdict, replace
import json

import pytest

from sinapsis_infra.provisioning import planner
from sinapsis_infra.hardware.cuda import candidates, compute_architectures, policy_for, version_parts
from sinapsis_infra.hardware.detection import parse_cuda_version
from sinapsis_infra.core.errors import CompatibilityError
from sinapsis_infra.core.models import (
    GPU,
    Acceleration,
    Backend,
    Capability,
    Host,
    ProvisionPlan,
    ProvisionRequest,
    Target,
)
from sinapsis_infra.runtimes.llama_cpp.native import choose_assets, cmake_flags
from sinapsis_infra.runtimes.providers import provider_spec
from sinapsis_infra.provisioning.recipes import docker_recipe, protected_constraints
from sinapsis_infra.provisioning.storage import read_plan
from sinapsis_infra.provisioning.verification import capability_probe, cuda_driver_probe

LINUX = Target("linux", "amd64")
WINDOWS = Target("windows", "amd64")


def host(driver: str = "13.2", cc: str = "8.6", toolkit: str | None = None) -> Host:
    return Host(
        LINUX,
        "amd64",
        "3.13.5",
        (GPU("GPU", "nvidia", cc, "580.99"),),
        "0.10.0",
        True,
        driver_cuda=driver,
        toolkit_cuda=toolkit,
    )


def request(**kwargs: object) -> ProvisionRequest:
    return replace(ProvisionRequest(backend=Backend.VENV, acceleration=Acceleration.CUDA), **kwargs)


def families(machine: Host, deps: tuple[Capability, ...], req: ProvisionRequest) -> list[str]:
    return [policy.version for policy in candidates(machine, deps, req, req.backend)]


@pytest.mark.parametrize(("driver", "expected"), [("12.6", "12.6"), ("12.8", "12.8"), ("13.2", "13.0")])
def test_driver_selects_family(driver: str, expected: str) -> None:
    assert families(host(driver), (Capability.TORCH,), request())[0] == expected


def test_numeric_ordering_and_detection() -> None:
    assert version_parts("12.10") > version_parts("12.8")
    assert parse_cuda_version("NVIDIA-SMI 580.1 Driver Version: 580.1 CUDA Version: 13.0") == "13.0"
    assert parse_cuda_version("Cuda compilation tools, release 12.6, V12.6.77", toolkit=True) == "12.6"
    assert parse_cuda_version("CUDA Version: N/A") is None


def test_blackwell_and_mixed_gpu_constraints() -> None:
    machine = host(cc="12.0")
    assert families(machine, (Capability.TORCH,), request()) == ["13.0", "12.8"]
    mixed = replace(machine, gpus=(*machine.gpus, GPU("Turing", "nvidia", "7.5")))
    assert compute_architectures(mixed) == ("75", "120")
    with pytest.raises(CompatibilityError, match="compute capability"):
        families(machine, (Capability.TORCH,), request(cuda_version="12.6"))


def test_explicit_override_strict() -> None:
    assert families(host(), (Capability.TORCH,), request(cuda_version="12.6")) == ["12.6"]
    with pytest.raises(CompatibilityError, match="driver reports"):
        families(host("12.6"), (Capability.TORCH,), request(cuda_version="13.0"))
    with pytest.raises(CompatibilityError, match="Unsupported CUDA family"):
        families(host(), (), request(cuda_version="99.0"))
    with pytest.raises(CompatibilityError, match="requires CUDA"):
        planner.validate_request(request(acceleration=Acceleration.CPU, cuda_version="12.6"))


def test_missing_driver_or_compute_capability() -> None:
    with pytest.raises(CompatibilityError, match="unknown"):
        families(replace(host(), driver_cuda=None), (Capability.TORCH,), request())
    with pytest.raises(CompatibilityError, match="compute capability"):
        families(replace(host(), gpus=(GPU("GPU", "nvidia"),)), (), request())


def test_provider_intersection_and_native_toolkit() -> None:
    assert families(host(), (Capability.TORCH, Capability.ONNX_GPU), request()) == ["12.8", "12.6"]
    assert families(host(toolkit="12.6"), (Capability.CUDA_DEVEL,), request()) == ["12.6"]
    assert families(
        host("12.8", toolkit="12.6"), (Capability.TORCH, Capability.LLAMA_CPP), request(allow_source_build=True)
    ) == ["12.6"]
    assert families(host("12.8"), (Capability.LLAMA_CPP,), request()) == ["12.4"]
    with pytest.raises(CompatibilityError, match="nvcc"):
        families(host(), (Capability.CUDA_DEVEL,), request())


@pytest.mark.parametrize("version", ["12.6", "12.8", "13.0"])
def test_combined_provider_uses_selected_version(version: str) -> None:
    spec = provider_spec(
        (Capability.TORCH, Capability.TRT, Capability.TORCH_TRT), Acceleration.CUDA, LINUX, cuda_version=version
    )
    policy = policy_for(version)
    assert policy.variant in spec.uv_options
    assert f"torch==2.9.0+{policy.variant}" in spec.requirements
    assert f"torch-tensorrt==2.9.0+{policy.variant}" in spec.requirements
    assert any(req.startswith(f"tensorrt-cu{policy.major}==") for req in spec.requirements)
    assert all(req in spec.requirements for req in policy.runtime_requirements)
    assert not spec.cuda_toolkit


def test_lock_rejects_wrong_torch_and_runtime() -> None:
    spec = provider_spec((Capability.TORCH,), Acceleration.CUDA, LINUX, cuda_version="12.6")

    def lock(name: str, version: str) -> str:
        return f"{name}=={version} --hash=sha256:{'0' * 64}\n"

    planner.validate_lock(
        lock("torch", "2.9.0+cu126") + lock("nvidia-cuda-runtime-cu12", "12.6.77"), spec, Acceleration.CUDA, "12.6"
    )
    with pytest.raises(CompatibilityError, match="Expected CUDA 12.6"):
        planner.validate_lock(lock("torch", "2.9.0+cu128"), spec, Acceleration.CUDA, "12.6")
    with pytest.raises(CompatibilityError, match="conflicts"):
        planner.validate_lock(lock("nvidia-cuda-runtime-cu12", "12.8.90"), spec, Acceleration.CUDA, "12.6")
    with pytest.raises(CompatibilityError, match="conflicts"):
        planner.validate_lock(lock("tensorrt-cu13-libs", "10.13.3.9"), spec, Acceleration.CUDA, "12.6")


def test_recipe_manifest_and_probes_follow_family() -> None:
    spec = provider_spec(
        (Capability.LLAMA_CPP,), Acceleration.CUDA, LINUX, cuda_version="12.6", llama_source=True, architectures=("86",)
    )
    plan = ProvisionPlan(
        Backend.DOCKER,
        Acceleration.CUDA,
        LINUX,
        "3.13",
        "0.10.0",
        "recipe",
        capabilities=spec.capabilities,
        build_packages=spec.build_packages,
        cuda_image="cuda@sha256:test",
        llama_source=True,
        uv_options=spec.uv_options,
        lock="llama-cpp-python==0.3.16 --hash=sha256:" + "0" * 64 + "\n",
        cuda_version="12.6",
        cuda_architectures=("86",),
    )
    recipe = docker_recipe(plan)
    assert "/usr/local/cuda-12.6" in recipe and "UV_TORCH_BACKEND=cu126" in recipe
    assert "CMAKE_CUDA_ARCHITECTURES=86" in recipe and "12.8" not in recipe
    assert "tensorrt-cu13<0" in protected_constraints(plan)
    assert "tensorrt-cu12<0" not in protected_constraints(plan)
    restored = read_plan(json.loads(json.dumps(asdict(plan))))
    assert restored == plan and restored.fingerprint == plan.fingerprint
    assert replace(plan, cuda_version="12.8").fingerprint != plan.fingerprint
    assert "12060" in cuda_driver_probe("12.6") and "13000" in cuda_driver_probe("13.0")
    assert "'13.0'" in capability_probe(Capability.TORCH, Acceleration.CUDA, "13.0")
    assert "libcudart.so.13" in capability_probe(Capability.CUDA_RUNTIME, Acceleration.CUDA, "13.0")
    assert "-DCMAKE_CUDA_ARCHITECTURES=75;86" in cmake_flags(Acceleration.CUDA, ("75", "86"))


def test_release_assets_match_exact_version_and_windows_runtime() -> None:
    def asset(name: str) -> dict[str, object]:
        return {
            "name": name,
            "browser_download_url": f"https://github.com/ggml-org/llama.cpp/releases/download/v1.0.0/{name}",
            "digest": "sha256:" + "a" * 64,
        }

    assets = [asset(f"llama-v1.0.0-bin-win-cuda-{version}-x64.zip") for version in ("12.6", "12.8", "13.0")]
    assets += [asset("cudart-llama-bin-win-cuda-12.6-x64.zip"), asset("cudart-llama-bin-win-cuda-13.0-x64.zip")]
    found = choose_assets(assets, WINDOWS, Acceleration.CUDA, "12.6")
    assert len(found) == 2 and all("12.6" in item.name for item in found)
    assert not choose_assets(assets, WINDOWS, Acceleration.CUDA, "12.8")
    assert not choose_assets(assets, WINDOWS, Acceleration.CUDA, "12.4")


def test_planner_tries_lower_candidate_after_resolution_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    attempted: list[str] = []

    def compile_profile(runner, plan, request, spec, packages):
        attempted.append(plan.cuda_version)
        if plan.cuda_version == "13.0":
            raise CompatibilityError("wheel missing")
        return plan, spec, f"torch==2.9.0+cu128 --hash=sha256:{'0' * 64}\n"

    monkeypatch.setattr(planner, "compile_profile", compile_profile)
    plan = ProvisionPlan(Backend.VENV, Acceleration.CUDA, LINUX, "3.13", "uv", "recipe")
    resolved, _, _ = planner.resolve_cuda_profile(None, plan, request(), host(), (Capability.TORCH,), ())
    assert resolved.cuda_version == "12.8" and attempted == ["13.0", "12.8"]
    attempted.clear()
    with pytest.raises(CompatibilityError, match="wheel missing"):
        planner.resolve_cuda_profile(None, plan, request(cuda_version="13.0"), host(), (Capability.TORCH,), ())
    assert attempted == ["13.0"]


def test_older_gpu_gets_compatible_torch_family() -> None:
    assert families(host(cc="6.1"), (Capability.TORCH,), request()) == ["12.6"]
    with pytest.raises(CompatibilityError):
        families(host(cc="6.1"), (Capability.TRT,), request())


def test_llama_index_cannot_silently_fall_back() -> None:
    from sinapsis_infra.provisioning.resolution import verify_llama_index

    expected = "https://abetlen.github.io/llama-cpp-python/whl/cu130"
    lock = "llama-cpp-python==0.3.16 \\\n    --hash=sha256:" + "0" * 64 + "\n"
    verify_llama_index(lock + f"    # from {expected}/\n", expected)
    with pytest.raises(CompatibilityError, match="did not resolve"):
        verify_llama_index(lock + "    # from https://pypi.org/simple\n", expected)
    with pytest.raises(CompatibilityError):
        verify_llama_index(lock, expected)


def test_prebuilt_before_source_across_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    attempted: list[tuple[str, bool]] = []

    def candidate(runner, plan, request, machine, deps, packages, policy, *, source_allowed):
        attempted.append((policy.version, source_allowed))
        if policy.version != "12.4" and not source_allowed:
            raise CompatibilityError("no matching wheel")
        return (
            replace(plan, cuda_version=policy.version),
            provider_spec((), Acceleration.CUDA, LINUX, cuda_version=policy.version),
            "",
        )

    monkeypatch.setattr(planner, "resolve_cuda_candidate", candidate)
    plan = ProvisionPlan(Backend.DOCKER, Acceleration.CUDA, LINUX, "3.13", "uv", "recipe")
    resolved, _, _ = planner.resolve_cuda_profile(
        None, plan, request(backend=Backend.DOCKER, allow_source_build=True), host(), (Capability.LLAMA_CPP,), ()
    )
    assert resolved.cuda_version == "12.4" and all(not source for _, source in attempted)


def test_docker_probes_daemon_gpu_not_host_gpu() -> None:
    from sinapsis_infra.core.commands import CommandResult

    class DockerProbe:
        def run(self, args, *, timeout=30, live=False, environment=None):
            if args[1:3] == ("image", "inspect"):
                return CommandResult(0, "image", "")
            assert args[:2] == ("docker", "run") and "--gpus" in args
            if "--query-gpu=name,compute_cap,driver_version" in args:
                return CommandResult(0, "Remote GPU, 12.0, 580.1", "")
            return CommandResult(0, "CUDA Version: 13.0", "")

    plan = ProvisionPlan(
        Backend.DOCKER, Acceleration.CUDA, LINUX, "3.13", "uv", "recipe", python_image="python@sha256:test"
    )
    observed = planner.target_cuda_host(DockerProbe(), plan, host("12.6", toolkit="12.6"))
    assert observed.driver_cuda == "13.0" and observed.toolkit_cuda is None
    assert compute_architectures(observed) == ("120",)


def test_native_source_fallback_respects_toolkit(monkeypatch: pytest.MonkeyPatch) -> None:
    from sinapsis_infra.core.models import NativeArtifact

    def compile_profile(runner, plan, request, spec, packages):
        return plan, spec, ""

    def native(version, target, acceleration, allow_source, cuda_version):
        if not allow_source:
            raise CompatibilityError("no prebuilt binary")
        return (NativeArtifact("source.tar.gz", "https://example.org/source", "0" * 64, True),)

    monkeypatch.setattr(planner, "compile_profile", compile_profile)
    monkeypatch.setattr(planner, "resolve_native", native)
    plan = ProvisionPlan(Backend.VENV, Acceleration.CUDA, LINUX, "3.13", "uv", "recipe")
    resolved, _, _ = planner.resolve_cuda_profile(
        None, plan, request(allow_source_build=True), host(toolkit="12.6"), (Capability.LLAMA_SERVER,), ()
    )
    assert resolved.cuda_version == "12.6" and resolved.native_artifacts[0].source

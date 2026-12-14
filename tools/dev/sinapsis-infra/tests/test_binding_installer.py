"""Test the opt-in installer without downloading or installing any packages."""

import sys
from dataclasses import replace

import pytest
from packaging.specifiers import SpecifierSet
from packaging.tags import Tag

from sinapsis_infra.cli import parse_args
from sinapsis_infra.core.commands import CommandResult
from sinapsis_infra.core.errors import CompatibilityError
from sinapsis_infra.core.constants import MANIFEST_FILE
from sinapsis_infra.runtimes.llama_cpp import bindings as installer
from sinapsis_infra.core.models import GPU, Acceleration, Host, Target


CPU = Host(Target("linux", "amd64"), "amd64", "3.13.5", (), "0.10.0", False)
CUDA = replace(CPU, gpus=(GPU("GPU", "nvidia", "8.6"),), driver_cuda="13.2", toolkit_cuda="13.0")


def test_cli() -> None:
    args = parse_args(["install", "llama-cpp-python", "--acceleration", "cuda", "--dry-run"])
    assert args.command == "install" and args.dry_run and args.acceleration == "cuda"


def test_cuda_policy_and_source() -> None:
    plans = installer.binding_candidates(CUDA, Acceleration.AUTO, allow_source=True)
    assert [plan.index for plan in plans[:3]] == ["cu130", "cu124", None]
    assert "llama-cpp-python:cmake.define.GGML_CUDA=ON" in plans[2].options
    assert "llama-cpp-python:cmake.define.CMAKE_CUDA_ARCHITECTURES=86" in plans[2].options
    assert all(p.acceleration != Acceleration.CPU for p in plans)
    assert installer.binding_candidates(CUDA, Acceleration.AUTO, allow_cpu_fallback=True)[-1].index == "cpu"


def test_blackwell_and_explicit_override() -> None:
    host = replace(CUDA, gpus=(GPU("GPU", "nvidia", "12.0"),))
    assert installer.binding_candidates(host, Acceleration.CUDA)[0].index == "cu130"
    with pytest.raises(CompatibilityError):
        installer.binding_candidates(host, Acceleration.CUDA, "12.4")
    with pytest.raises(CompatibilityError):
        installer.binding_candidates(CUDA, Acceleration.CUDA, "13.0", allow_cpu_fallback=True)


def test_cpu_metal_and_rosetta() -> None:
    assert installer.binding_candidates(CPU, Acceleration.AUTO)[0].index == "cpu"
    apple = replace(CPU, target=Target("macos", "arm64"), native_architecture="arm64", gpus=(GPU("Apple", "apple"),))
    assert installer.binding_candidates(apple, Acceleration.AUTO)[0].index == "metal"
    with pytest.raises(CompatibilityError):
        installer.binding_candidates(replace(apple, target=Target("macos", "amd64"), rosetta=True), Acceleration.METAL)


def test_rocm_vulkan_source_only() -> None:
    host = replace(CPU, gpus=(GPU("AMD", "amd"),))
    with pytest.raises(CompatibilityError):
        installer.binding_candidates(host, Acceleration.ROCM)
    plans = installer.binding_candidates(host, Acceleration.AUTO, allow_source=True)
    assert [p.acceleration for p in plans] == [Acceleration.ROCM, Acceleration.VULKAN]
    assert "llama-cpp-python:cmake.define.GGML_HIP=ON" in plans[0].options
    assert "llama-cpp-python:cmake.define.GGML_VULKAN=ON" in plans[1].options


def test_source_requires_matching_toolkit() -> None:
    with pytest.raises(CompatibilityError):
        installer.binding_candidates(replace(CUDA, toolkit_cuda=None), Acceleration.CUDA, from_source=True)


def test_wheel_matching(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(installer, "sys_tags", lambda: iter([Tag("py3", "none", "manylinux_2_35_x86_64")]))
    root = installer.RELEASES

    def wheel(release: str, version: str, tag: str = "manylinux_2_35_x86_64") -> str:
        return f"{root}{release}/llama_cpp_python-{version}-py3-none-{tag}.whl"

    good = wheel("v0.3.37-cu130", "0.3.37")
    cpu = wheel("v0.3.38", "0.3.38")
    links = [
        good,
        cpu,
        wheel("v0.3.38-cu124", "0.3.38"),
        wheel("v0.3.38-cu130", "0.3.38", "win_amd64"),
        wheel("v0.3.35-cu130", "0.3.35"),
        good.replace("github.com", "example.org"),
    ]
    assert installer.matching_wheels(links, SpecifierSet(">=0.3.36"), "cu130") == (good,)
    assert installer.matching_wheels(links, SpecifierSet(">=0.3.36"), "cpu") == (cpu,)
    assert not installer.matching_wheels(links, SpecifierSet("==0.3.36"), "cu130")


def test_yanked_links() -> None:
    parser = installer.WheelLinks("https://example.org/")
    parser.feed('<a href="ok.whl">ok</a><a href="bad.whl" data-yanked="broken">bad</a>')
    assert parser.links == ["https://example.org/ok.whl"]


class FakeRunner:
    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []

    def run(self, args: tuple[str, ...], *, timeout: int = 30, live: bool = False) -> CommandResult:
        self.calls.append(args)
        return CommandResult(0, "0.3.37" if "-c" in args else "", "")


def test_dry_run_and_gpu_requirement() -> None:
    runner = FakeRunner()
    result = installer.install_bindings(runner, CPU, dry_run=True)
    assert result["dry_run"] and not runner.calls
    with pytest.raises(CompatibilityError, match="GPU acceleration required"):
        installer.install_bindings(runner, CPU, dry_run=True, require_gpu=True)
    with pytest.raises(CompatibilityError, match="must satisfy"):
        installer.install_bindings(runner, CPU, dry_run=True, version="0.3.30")


def test_install_targets_current_python_and_verifies(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = FakeRunner()
    monkeypatch.setattr(installer, "ensure_unmanaged_environment", lambda: None)
    monkeypatch.setattr(installer, "discover_wheels", lambda *_: ("https://example.org/wheel.whl",))
    result = installer.install_bindings(runner, CPU)
    assert result["verification"] == "import-and-offload-capability"
    assert "--python" in runner.calls[0] and sys.executable in runner.calls[0]
    assert "--reinstall-package" in runner.calls[0] and "--no-sources" in runner.calls[0]
    assert runner.calls[1][:3] == (sys.executable, "-I", "-c")
    assert "check" in runner.calls[2]


def test_managed_environment_guard(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    (tmp_path / MANIFEST_FILE).write_text("{}")
    with pytest.raises(CompatibilityError, match="immutable"):
        installer.ensure_unmanaged_environment()

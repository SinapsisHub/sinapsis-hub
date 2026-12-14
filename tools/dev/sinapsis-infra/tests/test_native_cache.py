"""Regression tests for shared native runtime reuse and local discovery."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from sinapsis_infra.core.commands import CommandResult
from sinapsis_infra.core.errors import StateError
from sinapsis_infra.core.models import (
    Acceleration,
    Backend,
    Capability,
    NativeArtifact,
    ProvisionPlan,
    ProvisionRequest,
    Target,
)
from sinapsis_infra.runtimes.llama_cpp import cache

LINUX = Target("linux", "amd64")
VERSION = "v1.0.0"


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(cache.shutil, "which", lambda _: None)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    return tmp_path


def server_at(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"test server")
    return path


def runner_with_devices(devices: str = "CUDA0: NVIDIA GPU") -> Mock:
    runner = Mock()
    runner.run.side_effect = lambda argv, **_: CommandResult(
        0, f"version: {VERSION}" if argv[-1] == "--version" else devices, ""
    )
    return runner


def native_plan() -> ProvisionPlan:
    return ProvisionPlan(
        Backend.VENV,
        Acceleration.CUDA,
        LINUX,
        "3.13",
        "0.10",
        "recipe",
        capabilities=(Capability.LLAMA_SERVER,),
        cuda_version="13.0",
        cuda_architectures=("89",),
        native_artifacts=(NativeArtifact("server.tar.gz", "https://example.invalid/server", "a" * 64),),
    )


def test_local_bin_without_path(home: Path) -> None:
    server = server_at(home / ".local/bin/llama-server")
    found = cache.find_server(runner_with_devices(), ProvisionRequest(), LINUX, Acceleration.CUDA, ("13.0",))
    assert found is not None and found.executable == server


def test_wrong_accelerator_not_reused(home: Path) -> None:
    server_at(home / ".local/bin/llama-server")
    assert (
        cache.find_server(
            runner_with_devices("Available devices:\nMetal: Apple M4"),
            ProvisionRequest(),
            LINUX,
            Acceleration.CUDA,
            ("13.0",),
        )
        is None
    )


def test_initialization_log_not_a_device(home: Path) -> None:
    server_at(home / ".local/bin/llama-server")
    assert (
        cache.find_server(
            runner_with_devices("ggml_cuda_init: found 0 CUDA devices"),
            ProvisionRequest(),
            LINUX,
            Acceleration.CUDA,
            ("13.0",),
        )
        is None
    )


def test_explicit_version_not_silently_ignored(home: Path) -> None:
    server_at(home / ".local/bin/llama-server")
    request = ProvisionRequest(llama_version="v2.0.0", strict_llama_version=True)
    assert cache.find_server(runner_with_devices(), request, LINUX, Acceleration.CUDA, ("13.0",)) is None


def test_legacy_venv_discovery(home: Path) -> None:
    server = server_at(home / ".sinx-infra/venvs/old/bin/llama-server")
    found = cache.find_server(runner_with_devices(), ProvisionRequest(), LINUX, Acceleration.CUDA, ("13.0",))
    assert found is not None and found.executable == server


def test_native_identity_excludes_python_and_demo(home: Path) -> None:
    plan = native_plan()
    other = replace(plan, python="3.14", packages=("other-demo",), lock="different", recipe_sha256="other")
    assert cache.install_path(plan, VERSION) == cache.install_path(other, VERSION)
    assert cache.install_path(plan, VERSION).is_relative_to(home / ".cache/sinapsis/runtimes/llama-cpp")
    assert cache.install_path(plan, VERSION) != cache.install_path(replace(plan, cuda_version="12.8"), VERSION)


def test_publish_once_and_reuse_across_demos(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runner = runner_with_devices()
    plan = native_plan()
    path = cache.install_path(plan, VERSION)
    plan = replace(plan, native_server=str(path), native_version=VERSION)
    install = Mock(side_effect=lambda _runner, _artifacts, dest, *_args, **_kwargs: server_at(dest / "llama-server"))
    monkeypatch.setattr(cache, "prepare_native", install)
    cache.publish_server(runner, plan, home / "venv1")
    cache.publish_server(runner, replace(plan, python="3.14", packages=("demo-b",)), home / "venv2")
    assert install.call_count == 1
    found = cache.find_server(runner, ProvisionRequest(), LINUX, Acceleration.CUDA, ("13.0",), ("89",))
    assert found is not None and found.executable == path
    cache.verify_planned_server(runner, plan)
    path.write_bytes(b"changed")
    assert cache.find_server(runner, ProvisionRequest(), LINUX, Acceleration.CUDA, ("13.0",)) is None
    with pytest.raises(StateError, match="changed"):
        cache.verify_planned_server(runner, plan)


def test_xdg_cache(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(home / "alternate"))
    assert cache.cache_root() == home / "alternate/sinapsis/runtimes/llama-cpp"


def test_metal_device_probe(home: Path) -> None:
    path = server_at(home / ".local/bin/llama-server")
    assert cache.probe_server(runner_with_devices("Metal: Apple M4"), path, Acceleration.APPLE)


def test_cuda_planner_reuses_local_server_before_release_lookup(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from sinapsis_infra.core.models import GPU, Host
    from sinapsis_infra.provisioning import planner

    server = server_at(home / ".local/bin/llama-server")
    host = Host(LINUX, "amd64", "3.13.5", (GPU("GPU", "nvidia", "8.9"),), "0.10", False, driver_cuda="13.0")
    release = Mock(side_effect=AssertionError("Must not resolve release assets for existing server"))
    monkeypatch.setattr(planner, "resolve_native", release)
    plan, spec, lock = planner.resolve_cuda_profile(
        runner_with_devices(),
        replace(native_plan(), native_artifacts=()),
        ProvisionRequest(backend=Backend.VENV, acceleration=Acceleration.CUDA),
        host,
        (Capability.LLAMA_SERVER,),
        (),
    )
    assert plan.native_server == str(server)
    assert not plan.native_artifacts and not lock
    assert spec.capabilities == (Capability.LLAMA_SERVER,)
    release.assert_not_called()

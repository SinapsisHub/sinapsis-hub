"""Exercise provider composition, image layering and local example contracts."""

from dataclasses import replace
from pathlib import Path

import pytest

from sinapsis_infra.provisioning.backends import docker as backends
from sinapsis_infra.core.commands import CommandResult
from sinapsis_infra.core.errors import CompatibilityError
from sinapsis_infra.projects.examples import select_example
from sinapsis_infra.core.models import GPU, Acceleration, Backend, Capability, Host, ProvisionPlan, Target, Verification
from sinapsis_infra.provisioning.planner import base_profile, recipe_identity
from sinapsis_infra.runtimes.providers import choose_acceleration, provider_spec
from sinapsis_infra.provisioning.recipes import docker_recipe, protected_constraints
from sinapsis_infra.provisioning.resolution import split_packages
from sinapsis_infra.provisioning.verification import capability_probe

LINUX = Target("linux", "amd64")
MAC = Target("macos", "arm64")
ALL = frozenset({Acceleration.CPU, Acceleration.CUDA, Acceleration.APPLE})


def test_requirement_commas() -> None:
    assert split_packages(("sinapsis-one[torch,trt]>=1,<2,sinapsis-two",)) == (
        "sinapsis-one[torch,trt]<2,>=1",
        "sinapsis-two",
    )


def test_combined_cuda_runtime_without_toolkit() -> None:
    spec = provider_spec((Capability.TORCH, Capability.TRT), Acceleration.CUDA, LINUX, cuda_version="12.8")
    assert "cu128" in spec.uv_options
    assert any(value.startswith("tensorrt-cu12==") for value in spec.requirements)
    assert not spec.cuda_toolkit and not spec.build_packages
    assert Capability.LLAMA_CPP not in spec.capabilities


def test_explicit_cuda_access_does_not_pull_ml_packages() -> None:
    spec = provider_spec((), Acceleration.CUDA, LINUX, cuda_version="12.8")
    assert not spec.requirements and not spec.cuda_toolkit


def test_trt_requires_cuda() -> None:
    with pytest.raises(CompatibilityError, match="managed platform"):
        provider_spec((Capability.TRT,), Acceleration.CPU, LINUX)


def test_apple_selection_and_docker_fallback() -> None:
    host = Host(MAC, "arm64", "3.13.5", (GPU("Apple", "apple"),), "0.10.0", True)
    deps = (Capability.TORCH, Capability.LLAMA_CPP)
    assert choose_acceleration(Acceleration.AUTO, Backend.VENV, MAC, host, deps, ALL, False) == Acceleration.APPLE
    with pytest.raises(CompatibilityError):
        choose_acceleration(Acceleration.AUTO, Backend.DOCKER, Target("linux", "arm64"), host, deps, ALL, False)
    assert (
        choose_acceleration(Acceleration.AUTO, Backend.DOCKER, Target("linux", "arm64"), host, deps, ALL, True)
        == Acceleration.CPU
    )


def test_probe_code_parses() -> None:
    for capability in Capability:
        for acceleration in (Acceleration.CPU, Acceleration.CUDA, Acceleration.APPLE):
            code = capability_probe(capability, acceleration, "12.8" if acceleration == Acceleration.CUDA else None)
            if code:
                compile(code, "<probe>", "exec")


def test_source_build_keeps_compilers_out_of_final_image() -> None:
    spec = provider_spec(
        (Capability.LLAMA_CPP,), Acceleration.CUDA, LINUX, llama_source=True, cuda_version="12.8", architectures=("86",)
    )
    plan = ProvisionPlan(
        Backend.DOCKER,
        Acceleration.CUDA,
        LINUX,
        "3.13",
        "0.10.0",
        "test",
        capabilities=spec.capabilities,
        build_packages=spec.build_packages,
        llama_source=True,
        cuda_image="cuda@sha256:test",
        uv_options=spec.uv_options,
        cuda_version="12.8",
        cuda_architectures=("86",),
    )
    recipe = docker_recipe(plan)
    assert "AS builder" in recipe and "AS runtime" in recipe
    assert "build-essential" not in recipe.split("AS runtime", 1)[1]
    assert "CMAKE_CUDA_ARCHITECTURES" in " ".join(spec.uv_options)


def test_local_demo_variants() -> None:
    path = Path(__file__).parents[1] / "examples/bank-reconciliation/pyproject.toml"
    local = select_example(path, "bank-reconciliation", "local")
    remote = select_example(path, "bank-reconciliation", "openai")
    assert Capability.LLAMA_CPP in local.dependencies
    assert Capability.LLAMA_CPP not in remote.dependencies
    assert "sinapsis-openai" in remote.packages and "sinapsis-llama-cpp" not in remote.packages


class LayerDocker:
    """In-memory Docker command test double with distinct image identities."""

    def __init__(self, context: str = "default") -> None:
        self.context = context
        self.images: dict[str, str] = {}
        self.recipes: list[str] = []
        self.locks: list[str] = []
        self.builders: list[str] = []

    def run(self, args: tuple[str, ...], *, timeout: int = 30, live: bool = False, environment=None) -> CommandResult:
        if args[1:] == ("context", "show"):
            return CommandResult(0, self.context, "")
        if args[1:3] == ("image", "inspect"):
            image = self.images.get(args[-1])
            return CommandResult(0, image, "") if image else CommandResult(1, "", "No such image")
        if args[1:3] == ("buildx", "build"):
            builder = args[args.index("--builder") + 1]
            assert builder == self.context
            assert args.count("--builder") == 1
            assert "--load" in args
            self.builders.append(builder)
            directory = Path(args[-1])
            self.recipes.append((directory / "Dockerfile").read_text())
            self.locks.append((directory / "requirements.lock").read_text())
            self.images[args[args.index("--tag") + 1]] = f"sha256:layer{len(self.recipes)}"
        elif args[1] == "tag":
            self.images[args[-1]] = args[-2]
        elif args[1:3] == ("image", "rm"):
            self.images.pop(args[-1], None)
        else:
            raise AssertionError(args)
        return CommandResult(0, "", "")


@pytest.mark.parametrize("context", ["default", "desktop-linux", "custom-context"])
def test_application_extends_reusable_base(monkeypatch: pytest.MonkeyPatch, context: str) -> None:
    runner = LayerDocker(context)
    monkeypatch.setattr(
        backends, "verify_image", lambda _runner, _image, plan: Verification("3.13.5", plan.target, "0.10.0", True)
    )
    base_lock = f"torch==2.9.0+cpu --hash=sha256:{'1' * 64}\n"
    full_lock = base_lock + f"sinapsis-test==1.0 --hash=sha256:{'2' * 64}\n"
    plan = recipe_identity(
        ProvisionPlan(
            Backend.DOCKER,
            Acceleration.CPU,
            LINUX,
            "3.13",
            "0.10.0",
            "recipe",
            python_image="python@sha256:test",
            uv_image="uv@sha256:test",
            capabilities=(Capability.TORCH,),
            packages=("sinapsis-test",),
            lock=full_lock,
            base_lock=base_lock,
        )
    )
    assert not backends.ensure_image(runner, plan, False)[2]
    assert len(runner.recipes) == 2 and runner.locks == [base_lock, full_lock]
    assert runner.builders == [context, context]
    assert "FROM ${SINX_BASE_IMAGE}" in runner.recipes[1]
    assert backends.ensure_image(runner, base_profile(plan), True)[2]
    assert backends.ensure_image(runner, plan, True)[2]
    assert len(runner.recipes) == 2
    assert "tensorrt-cu12<0" in protected_constraints(plan)


def test_docker_execution_uses_verified_image_id() -> None:
    from sinapsis_infra.provisioning.execution import execution_args
    from sinapsis_infra.core.models import Environment

    plan = ProvisionPlan(Backend.DOCKER, Acceleration.CUDA, LINUX, "3.13", "0.10.0", "recipe")
    env = Environment(
        plan.fingerprint,
        Backend.DOCKER,
        "sinapsis/base:test",
        "sha256:immutable",
        plan,
        Verification("3.13.5", LINUX, "0.10.0", True),
    )
    args = execution_args(env, ("python", "--version"))
    assert "--gpus" in args and "--pull=never" in args
    assert args[-3:] == ("sha256:immutable", "python", "--version")

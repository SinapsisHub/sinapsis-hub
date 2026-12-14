"""Prevent duplicated filesystem layers after installing large native libraries."""

from dataclasses import replace

import pytest

from sinapsis_infra.core.models import Acceleration, Backend, ProvisionPlan, Target
from sinapsis_infra.provisioning.planner import recipe_identity
from sinapsis_infra.provisioning.recipes import docker_recipe


@pytest.fixture
def plan() -> ProvisionPlan:
    return ProvisionPlan(
        Backend.DOCKER,
        Acceleration.CUDA,
        Target("linux", "amd64"),
        "3.13",
        "0.10.0",
        "old-recipe",
        cuda_version="13.0",
        lock=f"torch==2.9.0+cu130 --hash=sha256:{'1' * 64}\n",
        uv_options=("--torch-backend", "cu130"),
    )


@pytest.mark.parametrize("application", [False, True])
def test_installation_uses_nonroot_owner(plan: ProvisionPlan, application: bool) -> None:
    recipe = docker_recipe(plan, application=application)
    sync = recipe.split(" pip sync ", 1)[0]
    assert sync.rsplit("USER ", 1)[1].startswith("sinx\nRUN ")
    assert "chown -R" not in recipe
    assert "COPY --chown=10001:10001 requirements.lock" in recipe
    assert "COPY --chown=10001:10001 constraints.txt" in recipe
    assert "COPY --chown=10001:10001 infrastructure.json" in recipe
    assert "target=/home/sinx/.cache/uv,uid=10001,gid=10001" in recipe
    assert "UV_CACHE_DIR=/home/sinx/.cache/uv" in recipe
    assert recipe.rsplit("USER ", 1)[1].startswith("sinx\n")


def test_foundation_creates_writable_environment(plan: ProvisionPlan) -> None:
    recipe = docker_recipe(plan)
    assert "install -d -o 10001 -g 10001 /opt/sinx" in recipe
    assert "USER sinx\nRUN uv --no-config venv" in recipe
    assert "UV_LINK_MODE=copy" in recipe
    assert "USER root\n" in recipe


def test_builder_copy_sets_ownership_without_second_layer(plan: ProvisionPlan) -> None:
    recipe = docker_recipe(replace(plan, build_packages=("build-essential",)))
    assert "COPY --from=builder --chown=10001:10001 /opt/sinx /opt/sinx" in recipe
    assert "chown -R" not in recipe
    assert "build-essential" not in recipe.split("AS runtime", 1)[1]


def test_empty_base_is_nonroot(plan: ProvisionPlan) -> None:
    recipe = docker_recipe(replace(plan, lock=""))
    assert "pip sync" not in recipe
    assert "chown -R" not in recipe
    assert recipe.rsplit("USER ", 1)[1].startswith("sinx\n")


def test_recipe_change_invalidates_previous_image(plan: ProvisionPlan) -> None:
    assert recipe_identity(plan).fingerprint != plan.fingerprint

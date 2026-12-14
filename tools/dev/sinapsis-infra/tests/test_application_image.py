"""Application aliases do not replace immutable cache identities."""

from dataclasses import replace
from unittest.mock import Mock, patch

from sinapsis_infra.core.models import Acceleration, Backend, ProvisionPlan, Target
from sinapsis_infra.provisioning.backends import docker
from sinapsis_infra.provisioning.planner import base_profile


def test_image_names() -> None:
    """Use the application name and actual CUDA family, not host hardware."""
    base = ProvisionPlan(Backend.DOCKER, Acceleration.CPU, Target("linux", "amd64"), "3.13", "uv", "recipe")
    app = replace(base, packages=("demo",), image_repository="sinapsis-bank-reconciliation")
    assert docker.image_tag(app) == f"sinapsis-bank-reconciliation:cpu-{app.fingerprint}"
    assert (
        docker.application_alias(replace(app, acceleration=Acceleration.CUDA, cuda_version="12.8"))
        == "sinapsis-bank-reconciliation:cuda128"
    )
    assert base_profile(app).image_repository is None
    assert base_profile(app).fingerprint == base_profile(base).fingerprint


def test_unmanaged_alias_preserved() -> None:
    """Never repoint an image name that infra does not own."""
    plan = ProvisionPlan(
        Backend.DOCKER, Acceleration.CPU, Target("linux", "amd64"), "3.13", "uv", "recipe", image_repository="demo"
    )
    with (
        patch.object(docker, "inspect_image", return_value="old"),
        patch.object(docker, "checked", return_value="<no value>") as command,
    ):
        docker.tag_application(Mock(), plan, "new")
    assert command.call_count == 1

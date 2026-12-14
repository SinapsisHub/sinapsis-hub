import json
from dataclasses import FrozenInstanceError, replace

import pytest

from sinapsis_infra.core.commands import CommandResult
from sinapsis_infra.core.errors import CompatibilityError, InfraError
from sinapsis_infra.core.models import Acceleration, Backend, Capability, DockerTarget, ProvisionRequest, Target
from sinapsis_infra.provisioning.planner import python_parts, resolve, resolve_image, validate_request


class ManifestRunner:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload
        self.calls: list[tuple[str, ...]] = []

    def run(self, args: tuple[str, ...], *, timeout: int = 30, live: bool = False, environment=None) -> CommandResult:
        self.calls.append(args)
        return CommandResult(0, json.dumps(self.payload), "")


@pytest.mark.parametrize("version", ["3.12", "2.7", "4.0", "3.13rc1", "3", "3.13;evil"])
def test_python_policy(version: str) -> None:
    with pytest.raises(CompatibilityError):
        python_parts(version)


def test_python_floor() -> None:
    assert python_parts("3.13.5") == (3, 13, 5)
    assert python_parts("3.14") == (3, 14)


@pytest.mark.parametrize(
    "provision_request",
    [
        ProvisionRequest(acceleration=Acceleration.ROCM),
        ProvisionRequest(acceleration=Acceleration.VULKAN),
        ProvisionRequest(no_build=True, allow_source_build=True),
        ProvisionRequest(base_only=True),
    ],
)
def test_invalid_requests_fail_explicitly(provision_request: ProvisionRequest) -> None:
    with pytest.raises(CompatibilityError):
        validate_request(provision_request)


def test_platform_specific_digest() -> None:
    digest = "sha256:" + "a" * 64
    runner = ManifestRunner(
        {
            "manifests": [
                {"platform": {"os": "linux", "architecture": "amd64"}, "digest": "sha256:" + "b" * 64},
                {"platform": {"os": "linux", "architecture": "arm64"}, "digest": digest},
                {"platform": {"os": "unknown", "architecture": "unknown"}, "digest": "attestation"},
            ]
        }
    )
    target = DockerTarget(Target("linux", "arm64"), "daemon", "desktop-linux")
    assert resolve_image(runner, "docker.io/library/python:3.13-slim", target) == (f"docker.io/library/python@{digest}")


def test_reject_missing_architecture() -> None:
    runner = ManifestRunner({"manifests": []})
    with pytest.raises(CompatibilityError):
        resolve_image(runner, "python:3.13-slim", DockerTarget(Target("linux", "arm64"), "x", "x"))


def test_reject_invalid_digest() -> None:
    runner = ManifestRunner(
        {"manifests": [{"platform": {"os": "linux", "architecture": "arm64"}, "digest": "not-a-digest"}]}
    )
    with pytest.raises(InfraError):
        resolve_image(runner, "python:3.13-slim", DockerTarget(Target("linux", "arm64"), "x", "x"))


class DockerPlanRunner:
    def run(self, args: tuple[str, ...], *, timeout: int = 30, live: bool = False, environment=None) -> CommandResult:
        if args[1] == "context":
            return CommandResult(0, "desktop-linux", "")
        if args[1] == "info":
            return CommandResult(0, json.dumps({"OSType": "linux", "Architecture": "aarch64", "ID": "test"}), "")
        return CommandResult(
            0,
            json.dumps(
                {"manifests": [{"platform": {"os": "linux", "architecture": "arm64"}, "digest": "sha256:" + "d" * 64}]}
            ),
            "",
        )


def test_docker_plan_identity() -> None:
    runner = DockerPlanRunner()
    request = ProvisionRequest(backend=Backend.DOCKER, name="one")
    plan = resolve(runner, request)
    assert plan.target == Target("linux", "arm64")
    assert plan.fingerprint == resolve(runner, replace(request, name="two", no_build=True)).fingerprint
    assert plan.fingerprint != replace(plan, recipe_sha256="changed").fingerprint
    with pytest.raises(FrozenInstanceError):
        setattr(plan, "python", "3.12")

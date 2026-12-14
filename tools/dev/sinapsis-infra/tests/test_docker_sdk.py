"""Test the SDK transport without requiring a Docker daemon or GPU."""

import json
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from sinapsis_infra.core.commands import CommandResult
from sinapsis_infra.core.constants import PROFILE_LABEL
from sinapsis_infra.provisioning.backends.docker_sdk import DockerSDKRunner, sdk_client
from sinapsis_infra.core.errors import CommandError


class DockerException(Exception):
    pass


class ImageNotFound(DockerException):
    pass


@pytest.fixture
def transport() -> tuple[DockerSDKRunner, Mock, Mock, ModuleType]:
    sdk = ModuleType("fake_docker")
    sdk.errors = SimpleNamespace(DockerException=DockerException, ImageNotFound=ImageNotFound)
    sdk.types = SimpleNamespace(DeviceRequest=Mock(side_effect=lambda **kwargs: kwargs))
    client = Mock()
    client.info.return_value = {"ID": "test-engine", "OSType": "linux", "Architecture": "x86_64"}
    cli = Mock()
    cli.run.return_value = CommandResult(0, json.dumps(client.info.return_value), "")
    runner = DockerSDKRunner(cli, lambda _sdk, _timeout: client, lambda: sdk)
    return runner, client, cli, sdk


def test_sdk_context_support(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.setenv("DOCKER_CONTEXT", "desktop-linux")
    sdk = ModuleType("fake_docker")
    sdk.from_env = Mock()
    sdk_client(sdk, 30)
    sdk.from_env.assert_called_once_with(timeout=30, use_context=True)
    monkeypatch.setenv("DOCKER_HOST", "tcp://example.invalid:2376")
    with pytest.raises(CommandError, match="only one"):
        sdk_client(sdk, 30)


def test_engine_image_management(transport) -> None:
    runner, client, cli, _ = transport
    image = client.images.get.return_value
    image.id = "sha256:abc"
    image.attrs = {"Config": {"Labels": {PROFILE_LABEL: "profile"}}}
    assert runner.run(("docker", "image", "inspect", "--format", "{{.Id}}", "base")).stdout == image.id
    label = '{{index .Config.Labels "' + PROFILE_LABEL + '"}}'
    assert runner.run(("docker", "image", "inspect", "--format", label, "base")).stdout == "profile"
    runner.run(("docker", "pull", "--platform", "linux/amd64", "python@sha256:abc"))
    client.images.pull.assert_called_once_with("python@sha256:abc", platform="linux/amd64")
    runner.run(("docker", "tag", image.id, "sinapsis/base:profile"))
    image.tag.assert_called_once_with("sinapsis/base", "profile")
    runner.run(("docker", "image", "rm", "sinapsis/base:staging"))
    client.images.remove.assert_called_once_with("sinapsis/base:staging", force=False)
    assert client.close.call_count == 5
    # Only the initial daemon identity cross-check touches CLI.
    assert cli.run.call_count == 1


def test_sdk_image_not_found_and_engine_failure(transport) -> None:
    runner, client, _, _ = transport
    client.images.get.side_effect = ImageNotFound("missing")
    result = runner.run(("docker", "image", "inspect", "missing"))
    assert result.returncode == 1 and "No such image" in result.stderr
    client.images.get.side_effect = DockerException("permission denied")
    with pytest.raises(CommandError, match="permission denied"):
        runner.run(("docker", "image", "inspect", "missing"))
    assert client.close.call_count == 2


def test_sdk_gpu_container_verification(transport) -> None:
    runner, client, _, sdk = transport
    container = client.containers.create.return_value
    container.wait.return_value = {"StatusCode": 17}
    container.logs.side_effect = [b"output\n", b"error\n"]
    result = runner.run(
        (
            "docker",
            "run",
            "--rm",
            "--pull=never",
            "--network=none",
            "--platform",
            "linux/amd64",
            "--gpus",
            "all",
            "sha256:abc",
            "python",
            "-c",
            "probe",
        ),
        timeout=120,
    )
    assert result == CommandResult(17, "output\n", "error\n")
    sdk.types.DeviceRequest.assert_called_once_with(driver="nvidia", count=-1, capabilities=[["gpu"]])
    client.containers.create.assert_called_once_with(
        "sha256:abc",
        ["python", "-c", "probe"],
        network_mode="none",
        auto_remove=False,
        platform="linux/amd64",
        device_requests=[{"driver": "nvidia", "count": -1, "capabilities": [["gpu"]]}],
    )
    container.start.assert_called_once_with()
    container.wait.assert_called_once_with(timeout=120)
    container.remove.assert_called_once_with(force=True, v=True)
    client.images.pull.assert_not_called()


def test_cleanup_on_wait_failure(transport) -> None:
    runner, client, _, _ = transport
    container = client.containers.create.return_value
    container.wait.side_effect = DockerException("wait failed")
    with pytest.raises(CommandError, match="wait failed"):
        runner.run(("docker", "run", "--rm", "--platform", "linux/arm64", "base", "python"))
    container.remove.assert_called_once_with(force=True, v=True)
    client.close.assert_called_once_with()


def test_buildx_remains_cli_and_daemon_mismatch_rejected(transport) -> None:
    runner, client, cli, _ = transport
    args = ("docker", "buildx", "build", "--load", ".")
    runner.run(args, timeout=120, live=True)
    cli.run.assert_called_with(args, timeout=120, live=True)
    client.info.return_value = {"ID": "another-engine"}
    with pytest.raises(CommandError, match="daemon changed"):
        runner.run(args)
    assert cli.run.call_count == 2


def test_sdk_cli_context_mismatch(transport) -> None:
    runner, _, cli, _ = transport
    cli.run.return_value = CommandResult(0, '{"ID":"other"}', "")
    with pytest.raises(CommandError, match="different daemons"):
        runner.run(("docker", "info", "--format", "{{json .}}"))


def test_native_command_does_not_load_sdk() -> None:
    cli = Mock()
    load = Mock(side_effect=AssertionError("SDK loaded for native execution"))
    runner = DockerSDKRunner(cli, sdk_loader=load)
    runner.run(("uv", "--version"))
    load.assert_not_called()
    cli.run.assert_called_once_with(("uv", "--version"), timeout=30, live=False)


def test_installed_sdk_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """Confirm SDK context and device APIs without making a daemon connection."""
    docker = pytest.importorskip("docker")
    initialize = Mock(return_value=None)
    context = Mock(return_value={"base_url": "unix:///tmp/sinx-test.sock"})
    monkeypatch.setattr(docker.DockerClient, "__init__", initialize)
    monkeypatch.setattr(docker.client.ContextAPI, "kwargs_from_context", context)
    docker.from_env(use_context=True, environment={"DOCKER_CONTEXT": "test-context"})
    context.assert_called_once_with(environment={"DOCKER_CONTEXT": "test-context"})
    assert initialize.call_args.kwargs["base_url"] == "unix:///tmp/sinx-test.sock"
    request = docker.types.DeviceRequest(driver="nvidia", count=-1, capabilities=[["gpu"]])
    assert request["Count"] == -1 and request["Capabilities"] == [["gpu"]]

"""Runtime reuse, endpoint allocation and credential isolation."""

import os
import secrets
import socket
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from sinapsis_contracts.local_api.env_vars import LOCAL_HOST_PORT, LOCAL_RUNTIME
from sinapsis_contracts.local_api.models import AgentResponse, HealthResponse

from sinapsis_infra.cli import parse_args
from sinapsis_infra.core.errors import InfraError
from sinapsis_infra.core.models import Acceleration, Backend, ProvisionRequest
from sinapsis_infra.launch import manager, processes
from sinapsis_infra.launch.config import LAUNCH, RuntimeSettings
from sinapsis_infra.launch.state import (
    RunningRuntime,
    credential_proof,
    publish_runtime,
    read_runtime,
    read_token,
    write_token,
)
from sinapsis_infra.projects.examples import merge_example


def example():
    """Small application declaration independent of Studio."""
    return merge_example(
        "demo", None, {"entrypoint": {"type": "agent"}, "config": "a.yaml"}, {}, schema=2, infra={"enabled": True}
    )


def test_backend_selection() -> None:
    """Native Metal and Docker selection remain compatible with existing flags."""
    assert parse_args(["launch", "demo", "--new-env"]).new_env
    with patch.object(manager.sys, "platform", "darwin"), patch.object(manager, "detect_docker") as probe:
        assert manager.launch_request(ProvisionRequest(), example()).backend == Backend.VENV
        probe.assert_not_called()
    with patch.object(manager.sys, "platform", "win32"), patch.object(manager, "detect_docker") as probe:
        assert manager.launch_request(ProvisionRequest(), example()).backend == Backend.DOCKER
        probe.side_effect = InfraError("offline")
        assert manager.launch_request(ProvisionRequest(), example()).backend == Backend.VENV


def test_configurable_ports(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default native ports are assigned by bind; explicit ports are retained."""
    monkeypatch.delenv(LOCAL_HOST_PORT.var_name, raising=False)
    native = RuntimeSettings.from_env(Backend.VENV)
    assert native.api_port == 0
    assert all(endpoint.endswith(":0") for endpoint in native.router_endpoints)
    with socket.socket() as occupied:
        occupied.bind((LOCAL_RUNTIME.host, 0))
        port = occupied.getsockname()[1]
        monkeypatch.setenv(LOCAL_HOST_PORT.var_name, str(port))
        assert RuntimeSettings.from_env(Backend.VENV).api_port == port
        with pytest.raises(InfraError, match="already in use"):
            manager.inference_port(native.model_copy(update={"inference_port": port}))


def test_docker_network_and_cleanup(tmp_path: Path) -> None:
    """Only the API is published, and Docker allocates its host port."""
    client = Mock()
    client.volumes.create.return_value.name = "temp-volume"
    client.networks.create.return_value.name = "private-network"
    settings = RuntimeSettings.from_env(Backend.DOCKER).model_copy(update={"api_port": 0})
    profile = SimpleNamespace(artifact_id="sha256:image", plan=SimpleNamespace(acceleration=Acceleration.CPU))
    router = Mock(
        id="router-id",
        attrs={
            "NetworkSettings": {
                "Ports": {f"{settings.internal_api_port}/tcp": [{"HostIp": LOCAL_RUNTIME.host, "HostPort": "49123"}]}
            }
        },
    )
    api = Mock(id="api-id")
    (tmp_path / "agent.yaml").write_text("agent: {}")
    (tmp_path / LAUNCH.registration_file).write_text("{}")
    for container in (router, api):
        container.get_archive.side_effect = lambda path: (
            iter([b"archive"]),
            {"mode": 0o444, "size": (tmp_path / Path(path).name).stat().st_size},
        )
        container.exec_run.return_value.exit_code = 0
    with (
        patch.object(processes, "load_sdk"),
        patch.object(processes, "sdk_client", return_value=client),
        ExitStack() as stack,
    ):
        runtime = processes.Docker(
            stack,
            tmp_path,
            Mock(assert_daemon=Mock()),
            settings,
            ("agent.yaml",),
            runtime_name="bank-local",
            owner_id="owner",
        )
        client.containers.create.side_effect = [router, api]
        runtime.spawn(profile, ("python",), {}, LAUNCH.router)
        runtime.spawn(profile, ("python",), {}, LAUNCH.api)
        first, second = client.containers.create.call_args_list
        assert first.kwargs["ports"] == {f"{settings.internal_api_port}/tcp": (LOCAL_RUNTIME.host, None)}
        assert first.kwargs["network"] == "private-network"
        assert second.kwargs["network_mode"] == "container:router-id"
        assert first.kwargs["name"] == "sinx-bank-local-router"
        assert second.kwargs["name"] == "sinx-bank-local-api"
        assert first.kwargs["labels"][LAUNCH.owner_label] == "owner"
        assert runtime.containers[0].id == "router-id"
        assert "ports" not in second.kwargs
        assert runtime.published_port() == 49123
    router.remove.assert_called_once()
    api.remove.assert_called_once()
    client.networks.create.return_value.remove.assert_called_once()


def test_no_clipboard(tmp_path: Path) -> None:
    """Fallback remains private and never logs the credential."""
    token = secrets.token_urlsafe(32)
    write_token(tmp_path, token)
    with (
        patch.object(manager.pyperclip, "copy", side_effect=manager.pyperclip.PyperclipException("hidden")),
        patch.object(manager, "sinapsis_logger") as logger,
    ):
        manager.copy_token(token, tmp_path)
        assert token not in str(logger.mock_calls)
    assert read_token(tmp_path) == token
    if os.name != "nt":
        assert (tmp_path / LAUNCH.token_file).stat().st_mode & 0o777 == 0o600


def test_reuse_preserves_ownership(tmp_path: Path) -> None:
    """Reuse calls the installed SDK but never provisions or stops services."""
    token = secrets.token_urlsafe(32)
    settings = RuntimeSettings.from_env(Backend.VENV)
    env = {"TEST_KEY": "private"}
    record = RunningRuntime(
        identity="request",
        profile="profile",
        backend=Backend.VENV,
        service_profiles=(),
        api_url=f"http://{LOCAL_RUNTIME.host}:49123",
        stream_id="router",
        agent_id="agent",
        credential_proof=credential_proof(token, env),
    )
    write_token(tmp_path, token)
    publish_runtime(tmp_path, record)
    assert read_runtime(tmp_path) == record
    infra = Mock()
    infra.store.existing.return_value = SimpleNamespace(fingerprint="profile", backend=Backend.VENV, daemon_id=None)
    infra.store.in_use.return_value.__enter__ = Mock()
    infra.store.in_use.return_value.__exit__ = Mock()
    with (
        patch.object(manager, "health", return_value=HealthResponse(status="ready", stream_id="router")),
        patch.object(manager, "verify_environment"),
        patch.object(manager, "report"),
        patch.object(
            manager,
            "register_in_environment",
            return_value=AgentResponse(agent_id="agent", status="running", stream_id="router"),
        ) as register,
    ):
        result = manager.reuse(record, infra, settings, tmp_path, "request", env)
        assert result["reused"] is True
        register.assert_called_once()
        infra.provision.assert_not_called()
        with pytest.raises(InfraError, match="incompatible"):
            manager.reuse(record, infra, settings, tmp_path, "request", {"TEST_KEY": "different"})
    assert token not in (tmp_path / LAUNCH.ready_file).read_text()


def test_missing_catalog_asset_stops_before_build(tmp_path: Path) -> None:
    from sinapsis_infra.projects.application import Application
    from sinapsis_infra.projects.discovery import Project
    from sinapsis_infra.provisioning.storage import Store
    from sinapsis_infra.core.errors import MetadataError

    demo = example()
    project = Project(str(tmp_path / "pyproject.toml"), "application", (demo,), None)
    application = Application(project, demo, ProvisionRequest(backend=Backend.DOCKER), ())
    infra = Mock(store=Store(tmp_path / "state"))
    with patch.object(manager, "prepare_application") as prepare, pytest.raises(MetadataError, match="a.yaml"):
        manager.launch(application, infra, local_wheel=True)
    prepare.assert_not_called()
    infra.provision.assert_not_called()

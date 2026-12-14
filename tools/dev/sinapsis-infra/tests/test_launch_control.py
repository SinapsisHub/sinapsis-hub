"""Runtime controls never acquire an environment or remove another owner's resources."""

import json
import secrets
from pathlib import Path
from unittest.mock import patch

import pytest

from sinapsis_contracts.local_api.env_vars import LOCAL_RUNTIME
from sinapsis_infra.cli import parse_args
from sinapsis_infra.core.errors import InfraError
from sinapsis_infra.core.models import Backend
from sinapsis_infra.launch import control
from sinapsis_infra.launch.config import LAUNCH
from sinapsis_infra.launch.state import ContainerRecord, RunningRuntime, publish_runtime, write_token


def make_runtime(root: Path, name: str, owner: str) -> Path:
    directory = control.private_directory(root, name, create=True)
    write_token(directory, secrets.token_urlsafe(32))
    publish_runtime(
        directory,
        RunningRuntime(
            identity="request",
            profile="profile",
            backend=Backend.DOCKER,
            service_profiles=(),
            api_url=f"http://{LOCAL_RUNTIME.host}:49123",
            stream_id="router",
            agent_id="agent",
            credential_proof="proof",
            owner_id=owner,
            example="bank",
            variant="local",
            containers=(ContainerRecord(role="router", name=f"sinx-{name}-router", id="immutable-id"),),
        ),
    )
    return directory


def test_select_exact_alias_and_reject_ambiguity(tmp_path: Path) -> None:
    first = make_runtime(tmp_path, "bank-local", "owner-one")
    assert control.select(tmp_path, "bank")[0] == first
    make_runtime(tmp_path, "bank-other", "owner-two")
    assert control.select(tmp_path, "bank-local")[0] == first
    with pytest.raises(InfraError, match="Multiple runtimes"):
        control.select(tmp_path, "bank")


def test_token_is_only_returned_when_explicit(tmp_path: Path) -> None:
    directory = make_runtime(tmp_path, "bank-local", "owner-one")
    value = (directory / LAUNCH.token_file).read_text()
    with patch("sinapsis_infra.launch.manager.copy_token", return_value=True) as copy:
        result = control.token(tmp_path, "bank")
    copy.assert_called_once_with(value, directory)
    assert value not in json.dumps(result)
    assert control.token(tmp_path, "bank", show=True) == {"token": value}


def test_stopping_targets_only_the_selected_generation(tmp_path: Path) -> None:
    directory = make_runtime(tmp_path, "bank-local", "owner-one")
    other = make_runtime(tmp_path, "bank-other", "owner-two")

    def acknowledge(_: float) -> None:
        assert control.stop_requested(directory, "owner-one")
        assert not control.stop_requested(directory, "new-owner")
        assert not control.stop_requested(other, "owner-two")
        (directory / LAUNCH.ready_file).unlink()

    with patch.object(control.time, "sleep", side_effect=acknowledge):
        assert control.stop(tmp_path, "bank-local") == {"stopped": "bank-local"}
    assert (other / LAUNCH.ready_file).is_file()


def test_cli_accepts_lifecycle_commands() -> None:
    assert parse_args(["launch", "bank", "-d"]).detach
    assert parse_args(["stop", "bank"]).name == "bank"
    assert parse_args(["ps", "--format", "json"]).format == "json"
    assert parse_args(["token", "bank", "--show"]).show


def test_detach_waits_for_its_own_ready_record(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    application = SimpleNamespace(
        request=SimpleNamespace(name="bank-local", backend=Backend.DOCKER),
        example=SimpleNamespace(name="bank", variant="local"),
    )
    directory = make_runtime(tmp_path, "bank-local", "previous-owner")
    process = Mock()
    process.poll.side_effect = [None, 0]
    with (
        patch.object(control.subprocess, "Popen", return_value=process) as spawn,
        patch.object(control.time, "sleep") as sleep,
        patch("sinapsis_infra.launch.manager.report") as report,
    ):
        result = control.detach(application, tmp_path, ["launch", "bank", "-d"], new_env=False)
    sleep.assert_called_once_with(LAUNCH.poll_interval)
    assert result["reused"] is True
    assert result["runtime"] == directory.name
    assert result["containers"][0]["id"] == "immutable-id"
    report.assert_called_once()
    assert "--owner-id" in spawn.call_args.args[0]


def test_detach_propagates_child_failure(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    application = SimpleNamespace(
        request=SimpleNamespace(name="bank-local", backend=Backend.DOCKER),
        example=SimpleNamespace(name="bank", variant="local"),
    )

    def fail(command: list[str], **_: object) -> Mock:
        owner = command[command.index("--owner-id") + 1]
        control.write_failure(tmp_path, "bank-local", owner, "start_agent | WorkerExited")
        return Mock(poll=lambda: 1)

    with (
        patch.object(control.subprocess, "Popen", side_effect=fail),
        pytest.raises(InfraError, match="start_agent \\| WorkerExited"),
    ):
        control.detach(application, tmp_path, ["launch", "bank", "-d"], new_env=False)

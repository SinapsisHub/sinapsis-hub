"""Control one managed launch without taking ownership of its resources."""

import math
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

from pydantic import BaseModel, ConfigDict
from sinapsis.logging import sinapsis_logger

from sinapsis_infra.core.errors import InfraError
from sinapsis_infra.launch.config import ENV, LAUNCH, RuntimeSettings
from sinapsis_infra.launch.services import health
from sinapsis_infra.launch.state import RunningRuntime, read_runtime, read_token
from sinapsis_infra.projects.application import Application
from sinapsis_infra.provisioning.storage import atomic_json, safe_name


class DetachedFailure(BaseModel):
    """Diagnostic emitted by a background CLI invocation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    error: str


class StopRequest(BaseModel):
    """A stop request addressed to exactly one generation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    owner_id: str


def private_directory(root: Path, name: str, *, create: bool = False) -> Path:
    """Validate the state directory before reading or writing credentials."""
    directory = root / LAUNCH.runtime_directory / safe_name(name)
    if directory.parent.is_symlink():
        raise InfraError("Managed runtime parent must not be a symbolic link")
    if create:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    if directory.is_symlink() or not directory.is_dir() or (os.name != "nt" and directory.stat().st_mode & 0o077):
        raise InfraError("Managed runtime directory must be private")
    return directory


def records(root: Path) -> list[tuple[Path, RunningRuntime]]:
    """Enumerate managed, published records, independent of the Docker daemon."""
    parent = root / LAUNCH.runtime_directory
    if parent.is_symlink():
        raise InfraError("Managed runtime parent must not be a symbolic link")
    if not parent.exists():
        return []
    result = []
    for directory in sorted(parent.iterdir()):
        if not directory.is_dir() or not (directory / LAUNCH.ready_file).exists():
            continue
        directory = private_directory(root, directory.name)
        if record := read_runtime(directory):
            result.append((directory, record))
    return result


def select(root: Path, name: str) -> tuple[Path, RunningRuntime]:
    """Prefer the exact alias; accept an example only when unambiguous."""
    safe_name(name)
    entries = records(root)
    for directory, record in entries:
        if directory.name == name:
            return directory, record
    matches = [(directory, record) for directory, record in entries if record.example == name]
    if len(matches) > 1:
        raise InfraError("Multiple runtimes match; select one of: " + ", ".join(path.name for path, _ in matches))
    if not matches:
        raise InfraError(f"No ready managed runtime named {name}; use sinx-infra ps")
    return matches[0]


def listing(root: Path) -> dict[str, object]:
    """Report live API reachability and recorded immutable container identities."""
    entries = []
    for directory, record in records(root):
        try:
            observed = health(record.api_url, read_token(directory))
        except (InfraError, OSError):
            observed = None
        entries.append(
            {
                "runtime": directory.name,
                "example": record.example,
                "variant": record.variant,
                "backend": record.backend.value,
                "api_url": record.api_url,
                "agent_id": record.agent_id,
                "status": "api-ready" if observed and observed.stream_id == record.stream_id else "unreachable",
                "containers": [item.model_dump(mode="json") for item in record.containers],
            }
        )
    return {"runtimes": entries}


def stop_requested(directory: Path, owner_id: str) -> bool:
    """Ignore a stale request intended for an earlier owner."""
    path = directory / LAUNCH.stop_file
    if not path.exists():
        return False
    if path.is_symlink():
        raise InfraError("Invalid stop request")
    try:
        request = StopRequest.model_validate_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return False
    except ValueError:
        raise InfraError("Invalid stop request") from None
    return request.owner_id == owner_id


def stop(root: Path, name: str) -> dict[str, object]:
    """Ask the original supervisor to release its own services and leases."""
    directory, record = select(root, name)
    if record.owner_id is None:
        raise InfraError("Runtime predates managed stop; use Ctrl+C in its original launcher")
    timeout = float(ENV.stop_timeout.value)
    if not math.isfinite(timeout) or timeout <= 0:
        raise InfraError("Invalid managed stop timeout")
    atomic_json(directory / LAUNCH.stop_file, StopRequest(owner_id=record.owner_id).model_dump())
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        current = read_runtime(directory)
        if current is None or current.owner_id != record.owner_id:
            return {"stopped": directory.name}
        time.sleep(LAUNCH.poll_interval)
    raise InfraError(f"Runtime {directory.name} has not acknowledged stop; inspect the original supervisor")


def token(root: Path, name: str, *, show: bool = False) -> dict[str, object]:
    """Copy a credential by default; expose it only on explicit request."""
    from sinapsis_infra.launch.manager import copy_token

    directory, _ = select(root, name)
    value = read_token(directory)
    if show:
        return {"token": value}
    return {"runtime": directory.name, "copied": copy_token(value, directory)}


def failure_path(directory: Path, owner_id: str) -> Path:
    """Use a validated generation ID rather than a caller-supplied filename."""
    return directory / f"supervisor-{uuid.UUID(owner_id).hex}.json"


def write_failure(root: Path, name: str, owner_id: str, message: str) -> None:
    """Publish the same safe diagnostic shown by the CLI to its waiting parent."""
    directory = private_directory(root, name)
    atomic_json(failure_path(directory, owner_id), DetachedFailure(error=message).model_dump())


def detach(application: Application, root: Path, argv: list[str], *, new_env: bool) -> dict[str, object]:
    """Start the existing launcher in a new session and wait for registration."""
    from sinapsis_infra.launch.manager import report, runtime_name, runtime_result

    settings = RuntimeSettings.from_env(application.request.backend)
    name = runtime_name(application, new_env)
    directory = private_directory(root, name, create=True)
    owner_id = uuid.uuid4().hex
    log_path = directory / f"supervisor-{owner_id}.log"
    diagnostic = failure_path(directory, owner_id)
    command = [
        sys.executable,
        "-m",
        "sinapsis_infra",
        *argv,
        "--runtime-name",
        name,
        "--owner-id",
        owner_id,
        "--example",
        application.example.name,
    ]
    if application.example.variant is not None:
        command.extend(("--variant", application.example.variant))
    # The parent is the only process that interacts with the terminal/clipboard.
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    with open(log_path, "xb", opener=lambda path, mode: os.open(path, mode, 0o600)) as log:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=os.name != "nt",
            creationflags=flags,
        )
    sinapsis_logger.info("Starting {} in background; startup log: {}", name, log_path)
    try:
        while True:
            record = read_runtime(directory)
            code = process.poll()
            if record is not None and ((record.owner_id == owner_id and code is None) or code == 0):
                # A successful short-lived child indicates validated reuse, not ownership transfer.
                report(record, read_token(directory), directory, settings)
                return runtime_result(directory, record, reused=record.owner_id != owner_id) | {"log": str(log_path)}
            if code is not None:
                message = f"Detached launch exited with code {code}"
                if diagnostic.is_file():
                    try:
                        failure = DetachedFailure.model_validate_json(diagnostic.read_text(encoding="utf-8"))
                        message = failure.error
                    except (OSError, ValueError):
                        pass
                raise InfraError(f"{message} | startup log: {log_path}")
            time.sleep(LAUNCH.poll_interval)
    except KeyboardInterrupt:
        sinapsis_logger.warning("Stopped waiting; background startup continues. Use sinx-infra ps and stop when ready.")
        raise
    finally:
        diagnostic.unlink(missing_ok=True)

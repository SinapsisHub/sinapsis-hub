"""Private runtime records; immutable provisioning state remains in Store."""

import hashlib
import hmac
import json
import os
from dataclasses import asdict, replace
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, field_validator
from sinapsis_contracts.local_api.env_vars import LOCAL_RUNTIME

from sinapsis_infra.core.errors import StateError
from sinapsis_infra.core.models import Backend
from sinapsis_infra.launch.config import LAUNCH, RuntimeSettings
from sinapsis_infra.projects.application import Application
from sinapsis_infra.provisioning.project_lock import file_digest
from sinapsis_infra.provisioning.indexes import registry_options
from sinapsis_infra.provisioning.storage import atomic_json


class ContainerRecord(BaseModel):
    """Immutable Docker container identity and its human-readable name."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: str
    name: str
    id: str


class RunningRuntime(BaseModel):
    """Published only after authenticated API health and agent registration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    identity: str
    profile: str
    backend: Backend
    service_profiles: tuple[str, ...]
    api_url: str
    stream_id: str
    agent_id: str
    credential_proof: str
    api_container: str | None = None
    daemon_id: str | None = None
    owner_id: str | None = None
    example: str | None = None
    variant: str | None = None
    containers: tuple[ContainerRecord, ...] = ()

    @field_validator("api_url")
    @classmethod
    def private_url(cls, value: str) -> str:
        """Do not send credentials to an endpoint supplied by malformed state."""
        url = urlsplit(value)
        if (
            url.scheme != "http"
            or url.hostname != LOCAL_RUNTIME.host
            or not url.port
            or url.username
            or url.password
            or url.path
            or url.query
            or url.fragment
        ):
            raise ValueError("Invalid managed API origin")
        return value


def identity(application: Application, settings: RuntimeSettings, files: Path) -> str:
    """Hash requested inputs, not allocated ports, secret values or mutable aliases."""
    request = replace(application.request, no_build=False, name=None, refresh=False)
    payload = {
        "project": application.project.path,
        "revision": application.project.revision,
        "request": asdict(request),
        "registries": registry_options(request),
        "example": asdict(application.example),
        "services": [
            (name, asdict(replace(item, name=None, no_build=False, refresh=False)))
            for name, item in application.services
        ],
        "settings": settings.model_dump(mode="json"),
        "files": {p.relative_to(files).as_posix(): file_digest(p) for p in sorted(files.rglob("*")) if p.is_file()},
    }
    if request.project_file:
        project = Path(request.project_file)
        payload["metadata"] = {
            p.name: file_digest(p)
            for p in (project, project.parent / "uv.lock", project.parent / "uv.toml")
            if p.is_file()
        }
    payload["infrastructure_metadata"] = {path: file_digest(Path(path)) for path in request.metadata_paths}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def credential_proof(token: str, environment: dict[str, str]) -> str:
    """Compare declared environment values without persisting them in state."""
    return hmac.new(token.encode(), json.dumps(environment, sort_keys=True).encode(), hashlib.sha256).hexdigest()


def write_token(directory: Path, token: str) -> None:
    """The token file is created exclusively, inside a private runtime directory."""
    path = directory / LAUNCH.token_file
    with open(path, "x", encoding="utf-8", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
        stream.write(token)


def read_token(directory: Path) -> str:
    """Read only this runtime's private credential file."""
    path = directory / LAUNCH.token_file
    if path.is_symlink() or not path.is_file():
        raise StateError("Runtime credential is missing; stop the old runtime before restarting")
    if os.name != "nt" and path.stat().st_mode & 0o077:
        raise StateError("Runtime credential permissions are not private")
    token = path.read_text(encoding="utf-8")
    if not 32 <= len(token) <= 256 or not all(char.isascii() and (char.isalnum() or char in "-_") for char in token):
        raise StateError("Invalid runtime credential")
    return token


def read_runtime(directory: Path) -> RunningRuntime | None:
    """Fail closed on malformed records rather than start over an unknown runtime."""
    path = directory / LAUNCH.ready_file
    if not path.exists():
        return None
    if path.is_symlink():
        raise StateError("Runtime record must not be a symbolic link")
    try:
        return RunningRuntime.model_validate_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        raise StateError("Invalid running runtime record; inspect the existing runtime") from None


def publish_runtime(directory: Path, record: RunningRuntime) -> None:
    """Store no plaintext credentials in the runtime record."""
    atomic_json(directory / LAUNCH.ready_file, record.model_dump(mode="json"))

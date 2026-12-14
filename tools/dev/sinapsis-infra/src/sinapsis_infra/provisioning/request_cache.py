"""Map stable Docker provisioning intent to a verified, immutable profile."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from sinapsis_infra.core.constants import PYTHON_IMAGE, UV_IMAGE
from sinapsis_infra.core.errors import StateError
from sinapsis_infra.core.models import DockerTarget, Environment, ProvisionRequest
from sinapsis_infra.provisioning.indexes import registry_options
from sinapsis_infra.provisioning.project_lock import file_digest
from sinapsis_infra.provisioning.storage import Store, atomic_json, safe_name

# Increment when resolution policy changes incompatibly with recorded requests.
REQUEST_CACHE_VERSION = 1


class CachedRequest(BaseModel):
    """A reference to a verified profile, not a second copy of the plan."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fingerprint: str = Field(pattern=r"^[a-f0-9]{64}$")


def request_key(request: ProvisionRequest, daemon: DockerTarget) -> str:
    """Exclude launch aliases and ephemeral paths; hash actual packaging inputs."""
    normalized = replace(
        request,
        name=None,
        no_build=False,
        refresh=False,
        native_state_root=None,
        local_wheels=(),
        metadata_paths=(),
        project_file=None,
    )
    project_inputs = {}
    if request.project_file:
        project = Path(request.project_file).resolve()
        project_inputs = {
            path.name: file_digest(path)
            for path in (project, project.parent / "uv.lock", project.parent / "uv.toml")
            if path.is_file()
        }
        if project.name not in project_inputs:
            raise StateError("Application project metadata is missing")
    payload = {
        "version": REQUEST_CACHE_VERSION,
        "request": asdict(normalized),
        "daemon_id": daemon.daemon_id,
        "target": asdict(daemon.target),
        "foundation": (PYTHON_IMAGE, UV_IMAGE),
        "registries": registry_options(request),
        "project_inputs": project_inputs,
        "metadata": sorted(file_digest(Path(path)) for path in request.metadata_paths),
        "wheels": sorted((Path(path).name, file_digest(Path(path))) for path in request.local_wheels),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def record_path(store: Store, key: str) -> Path:
    """Use a separate namespace so cache maintenance can still remove profiles."""
    path = store.root / "requests" / f"{safe_name(key)}.json"
    if path.parent.is_symlink() or path.is_symlink():
        raise StateError("Invalid request cache location")
    return path


def cached_profile(store: Store, key: str) -> Environment | None:
    """An absent profile after cache cleanup is a normal cache miss."""
    path = record_path(store, key)
    if not path.exists():
        return None
    try:
        record = CachedRequest.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StateError("Invalid Docker request cache record") from exc
    return store.existing(record.fingerprint)


def remember(store: Store, key: str, environment: Environment) -> None:
    """Publish the request mapping only after the environment was verified."""
    atomic_json(record_path(store, key), CachedRequest(fingerprint=environment.fingerprint).model_dump(mode="json"))

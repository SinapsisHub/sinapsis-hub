"""Atomic state registration and conservative cross-platform installation locking."""

import json
import os
import re
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import cast

from sinapsis.logging import sinapsis_logger

from sinapsis_infra.core.constants import STATE_SCHEMA_VERSION
from sinapsis_infra.hardware.detection import json_object, text_field
from sinapsis_infra.core.errors import InfraError, StateError
from sinapsis_infra.core.models import (
    Acceleration,
    Backend,
    Capability,
    Environment,
    EditableProject,
    NativeArtifact,
    ProvisionPlan,
    PythonRuntime,
    Target,
    Verification,
)


def safe_name(name: str) -> str:
    """Restrict aliases to a portable, case-insensitive filename alphabet."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,95}", name):
        raise StateError("Names must contain 1–96 lowercase letters, digits, underscores or hyphens.")
    if re.fullmatch(r"con|prn|aux|nul|com[1-9]|lpt[1-9]", name):
        raise StateError("Name is reserved on Windows.")
    return name


def atomic_json(path: Path, payload: object) -> None:
    """Write a JSON file atomically on its destination filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None and temp.exists():
            temp.unlink()


def object_field(data: dict[str, object], key: str) -> dict[str, object]:
    """Require a nested mapping in an environment manifest."""
    value = data.get(key)
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in cast(dict[object, object], value)):
        raise StateError(f"Invalid manifest object: {key}")
    return cast(dict[str, object], value)


def optional_text(data: dict[str, object], key: str) -> str | None:
    """Read a nullable string."""
    return None if data.get(key) is None else text_field(data, key)


def read_target(data: dict[str, object]) -> Target:
    """Reconstruct the recorded platform."""
    target = object_field(data, "target")
    return Target(text_field(target, "os"), text_field(target, "architecture"))


def read_interpreter(data: dict[str, object]) -> PythonRuntime | None:
    """Reconstruct the optional native interpreter identity."""
    if data.get("interpreter") is None:
        return None
    value = object_field(data, "interpreter")
    return PythonRuntime(
        text_field(value, "executable"),
        text_field(value, "version"),
        read_target(value),
        text_field(value, "executable_sha256"),
        text_field(value, "abi"),
    )


def text_items(data: dict[str, object], key: str) -> tuple[str, ...]:
    """Read a list of strings from persisted state."""
    value = data.get(key, [])
    if not isinstance(value, list) or not all(isinstance(item, str) for item in cast(list[object], value)):
        raise StateError(f"Invalid manifest list: {key}")
    return tuple(cast(list[str], value))


def read_artifacts(data: dict[str, object]) -> tuple[NativeArtifact, ...]:
    """Reconstruct hash-pinned native artifact records."""
    raw = data.get("native_artifacts", [])
    if not isinstance(raw, list):
        raise StateError("Invalid native artifact list")
    result: list[NativeArtifact] = []
    for item in cast(list[object], raw):
        if not isinstance(item, dict):
            raise StateError("Invalid native artifact")
        fields = cast(dict[str, object], item)
        result.append(
            NativeArtifact(
                text_field(fields, "name"),
                text_field(fields, "url"),
                text_field(fields, "sha256"),
                fields.get("source") is True,
            )
        )
    return tuple(result)


def read_editable(data: dict[str, object]) -> EditableProject | None:
    """Reconstruct local source identity, if present in a development profile."""
    if data.get("editable") is None:
        return None
    value = object_field(data, "editable")
    return EditableProject(
        text_field(value, "path"),
        text_field(value, "name"),
        text_field(value, "version"),
        text_items(value, "extras"),
        text_field(value, "pyproject_sha256"),
    )


def read_plan(data: dict[str, object]) -> ProvisionPlan:
    """Reconstruct and validate the immutable plan."""
    if data.get("schema_version") != STATE_SCHEMA_VERSION:
        raise StateError("Unsupported plan schema")
    if data.get("uv_sources") is not None:
        raise StateError("Obsolete source-binding profile; re-provision with the current release.")
    lock, base_lock = data.get("lock", ""), data.get("base_lock", "")
    if not isinstance(lock, str) or not isinstance(base_lock, str):
        raise StateError("Invalid lockfile in profile")
    return ProvisionPlan(
        Backend(text_field(data, "backend")),
        Acceleration(text_field(data, "acceleration")),
        read_target(data),
        text_field(data, "python"),
        text_field(data, "uv"),
        text_field(data, "recipe_sha256"),
        read_interpreter(data),
        optional_text(data, "python_image"),
        optional_text(data, "uv_image"),
        capabilities=tuple(Capability(value) for value in text_items(data, "capabilities")),
        packages=text_items(data, "packages"),
        lock=lock,
        base_lock=base_lock,
        uv_options=text_items(data, "uv_options"),
        system_packages=text_items(data, "system_packages"),
        build_packages=text_items(data, "build_packages"),
        cuda_image=optional_text(data, "cuda_image"),
        llama_source=data.get("llama_source") is True,
        native_artifacts=read_artifacts(data),
        cuda_version=optional_text(data, "cuda_version"),
        cuda_architectures=text_items(data, "cuda_architectures"),
        native_server=optional_text(data, "native_server"),
        native_version=optional_text(data, "native_version"),
        native_server_sha256=optional_text(data, "native_server_sha256"),
        editable=read_editable(data),
        project_manifest=optional_text(data, "project_manifest"),
        project_lock=optional_text(data, "project_lock"),
        image_repository=optional_text(data, "image_repository"),
        index_options=text_items(data, "index_options"),
    )


def read_environment(path: Path) -> Environment:
    """Read a ready environment and reject malformed or inconsistent identities."""
    try:
        data = json_object(path.read_text(encoding="utf-8"))
        if data.get("schema_version") != STATE_SCHEMA_VERSION:
            raise StateError(
                "Unsupported environment state schema. Re-provision the profile with this release; existing artifacts are not deleted."
            )
        plan = read_plan(object_field(data, "plan"))
        result = object_field(data, "verification")
        if result.get("cpu_ok") is not True:
            raise StateError("Environment has no successful CPU verification")
        verification = Verification(
            text_field(result, "python"),
            read_target(result),
            text_field(result, "uv"),
            True,
            text_items(result, "capabilities"),
        )
        env = Environment(
            text_field(data, "fingerprint"),
            Backend(text_field(data, "backend")),
            text_field(data, "artifact"),
            text_field(data, "artifact_id"),
            plan,
            verification,
            optional_text(data, "daemon_id"),
        )
    except (OSError, ValueError) as exc:
        raise StateError(f"Cannot read environment manifest {path}: {exc}") from exc
    if env.fingerprint != plan.fingerprint or env.backend != plan.backend:
        raise StateError(f"Environment manifest identity mismatch: {path}")
    return env


class Store:
    """Manage local ready-state records; aliases never own or delete artifacts."""

    def __init__(self, root: Path) -> None:
        """Use an explicit, resolved local state directory."""
        self.root = root.expanduser().resolve()

    @contextmanager
    def locked(self) -> Iterator[None]:
        """Serialize mutations using an atomic directory; never steal stale locks."""
        self.root.mkdir(parents=True, exist_ok=True)
        lock = self.root / ".provision.lock"
        try:
            lock.mkdir()
        except FileExistsError as exc:
            raise StateError(
                f"Provisioning locked at {lock}. If a process crashed, verify it "
                "is stopped before removing the lock directory."
            ) from exc
        try:
            (lock / "owner").write_text(str(os.getpid()), encoding="utf-8")
            yield
        finally:
            (lock / "owner").unlink(missing_ok=True)
            lock.rmdir()

    def active(self, identity: str) -> bool:
        """Report whether a managed execution holds a usage marker."""
        directory = self.root / ".active" / safe_name(identity)
        return directory.exists() and any(directory.iterdir())

    @contextmanager
    def in_use(self, identity: str) -> Iterator[None]:
        """Register a process usage marker under the same lock used by cleanup."""
        directory = self.root / ".active" / safe_name(identity)
        marker = directory / f"{os.getpid()}-{uuid.uuid4().hex}"
        with self.locked():
            directory.mkdir(parents=True, exist_ok=True)
            marker.touch(exist_ok=False)
        try:
            yield
        finally:
            # Each invocation owns only its unique marker. Keep the directory to
            # avoid racing other users creating or removing markers.
            marker.unlink(missing_ok=True)

    def venv_path(self, fingerprint: str) -> Path:
        """Return the permanent venv location; do not relocate environments."""
        return self.root / "venvs" / safe_name(fingerprint)

    def alias_path(self, name: str) -> Path:
        """Return a safe ready-state alias path."""
        return self.root / "aliases" / f"{safe_name(name)}.json"

    def register(self, name: str, environment: Environment) -> None:
        """Publish a profile and then its user-facing alias after verification."""
        atomic_json(self.profile_path(environment.fingerprint), asdict(environment))
        atomic_json(self.alias_path(name), asdict(environment))

    def profile_path(self, fingerprint: str) -> Path:
        """Return the immutable profile record location."""
        return self.root / "profiles" / f"{safe_name(fingerprint)}.json"

    def inspect(self, name: str) -> Environment:
        """Read a named ready environment without running it."""
        return read_environment(self.alias_path(name))

    def existing(self, fingerprint: str) -> Environment | None:
        """Read an existing profile if registered."""
        path = self.profile_path(fingerprint)
        return read_environment(path) if path.exists() else None

    def records(self, directory: str) -> Iterator[tuple[Path, Environment]]:
        """Enumerate readable records, preserving unknown or malformed state."""
        for path in sorted((self.root / directory).glob("*.json")):
            try:
                if path.is_symlink():
                    raise StateError(f"Unexpected symbolic link: {path}")
                yield path, read_environment(path)
            except (InfraError, OSError, ValueError, TypeError) as exc:
                sinapsis_logger.warning("Ignoring unreadable state {}: {}", path, exc)

    def invalidate(self, fingerprint: str) -> None:
        """Remove a profile and matching aliases while holding the store lock."""
        for directory in ("profiles", "aliases"):
            if (self.root / directory).is_symlink():
                raise StateError(f"Refusing to modify symlinked state directory: {directory}")
        self.profile_path(fingerprint).unlink(missing_ok=True)
        for path, environment in self.records("aliases"):
            if environment.fingerprint == fingerprint:
                path.unlink(missing_ok=True)

    def missing_venv(self, environment: Environment) -> bool:
        """Recognise a missing local artifact without following an external path."""
        if environment.backend != Backend.VENV:
            return False
        path = self.venv_path(environment.fingerprint)
        return str(path) == environment.artifact and not path.exists() and not path.is_symlink()

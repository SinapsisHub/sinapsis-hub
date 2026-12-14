"""Validate local Sinapsis infrastructure metadata without importing packages."""

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from sinapsis_infra.core.constants import SCHEMA_VERSION
from sinapsis_infra.core.errors import MetadataError
from sinapsis_infra.core.models import Acceleration, Backend, Capability

PYPROJECT = "pyproject.toml"


@dataclass(frozen=True, slots=True)
class Requirements:
    """Infrastructure constraints contributed by a package or extra."""

    dependencies: tuple[Capability, ...]
    accelerators: tuple[str, ...]
    backends: tuple[Backend, ...]


@dataclass(frozen=True, slots=True)
class PackageMetadata:
    """Versioned local metadata ready for later package resolution."""

    name: str
    version: str | None
    enabled: bool
    requirements: Requirements
    extras: tuple[tuple[str, Requirements], ...]


def table(value: object, name: str) -> dict[str, object]:
    """Require a TOML mapping with string keys."""
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in cast(dict[object, object], value)):
        raise MetadataError(f"{name} must be a TOML table")
    return cast(dict[str, object], value)


def string_list(value: object, name: str) -> tuple[str, ...]:
    """Validate and deduplicate a list of strings."""
    if not isinstance(value, list) or not all(isinstance(v, str) for v in cast(list[object], value)):
        raise MetadataError(f"{name} must be a list of strings")
    return tuple(dict.fromkeys(cast(list[str], value)))


def parse_requirements(data: dict[str, object]) -> Requirements:
    """Validate declared capabilities, accelerators and backend constraints."""
    accelerators = string_list(data.get("accelerators", ["any"]), "accelerators")
    if not accelerators or ("any" in accelerators and len(accelerators) > 1):
        raise MetadataError("accelerators must be nonempty; 'any' cannot be mixed with others")
    supported = {a.value for a in Acceleration if a != Acceleration.AUTO} | {"any"}
    if not set(accelerators) <= supported:
        raise MetadataError(f"Unknown accelerators: {set(accelerators) - supported}")
    try:
        deps = tuple(Capability(v) for v in string_list(data.get("dependencies", []), "dependencies"))
        backends = tuple(
            Backend(v)
            for v in string_list(data.get("backends", [Backend.DOCKER.value, Backend.VENV.value]), "backends")
        )
    except ValueError as exc:
        raise MetadataError(f"Invalid infrastructure declaration: {exc}") from exc
    if not backends or Backend.AUTO in backends:
        raise MetadataError("backends must specify docker and/or venv")
    return Requirements(deps, accelerators, backends)


def load_metadata(path: Path) -> PackageMetadata:
    """Read a local pyproject.toml, validate schema and declared extras."""
    try:
        with path.open("rb") as stream:
            data = tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise MetadataError(f"Cannot load {path}: {exc}") from exc
    project = table(data.get("project"), "project")
    tool = table(data.get("tool", {}), "tool")
    sinapsis = table(tool.get("sinapsis", {}), "tool.sinapsis")
    infra = table(sinapsis.get("infra"), "tool.sinapsis.infra")
    schema_version = infra.get("schema_version")
    if type(schema_version) is not int or schema_version not in (1, SCHEMA_VERSION):
        raise MetadataError(f"Expected infrastructure schema_version = 1 or {SCHEMA_VERSION}")
    unknown = infra.keys() - {"schema_version", "enabled", "dependencies", "accelerators", "backends", "extras"}
    if schema_version == SCHEMA_VERSION:
        unknown = infra.keys() - {"schema_version", "enabled", "accelerators", "backends", "extras", "services"}
    if unknown:
        raise MetadataError(f"Unknown infrastructure fields: {unknown}")
    enabled = infra.get("enabled", False)
    name, version = project.get("name"), project.get("version")
    if not isinstance(enabled, bool) or not isinstance(name, str) or not name:
        raise MetadataError("Invalid package name or enabled flag")
    if version is not None and not isinstance(version, str):
        raise MetadataError("project.version must be a string")
    declared = table(project.get("optional-dependencies", {}), "project.optional-dependencies")
    extras = table(infra.get("extras", {}), "infra.extras")
    if not extras.keys() <= declared.keys():
        raise MetadataError(f"Unknown Python extras: {extras.keys() - declared.keys()}")
    if schema_version == SCHEMA_VERSION and any("dependencies" in table(value, key) for key, value in extras.items()):
        raise MetadataError("Schema 2 extras may declare constraints, not dependencies")
    parsed = tuple((key, parse_requirements(table(value, key))) for key, value in sorted(extras.items()))
    return PackageMetadata(name, version, enabled, parse_requirements(infra), parsed)

"""Identity and validation of explicitly selected local Python source."""

import hashlib
import tomllib
from pathlib import Path
from typing import cast

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

from sinapsis_infra.core.errors import MetadataError, StateError
from sinapsis_infra.core.models import EditableProject
from sinapsis_infra.projects.metadata import PYPROJECT, table


def resolve_editable(path: str, packages: tuple[str, ...]) -> EditableProject:
    """Identify the selected distribution and extras without trusting sibling sources."""
    directory = Path(path).resolve()
    try:
        content = (directory / PYPROJECT).read_bytes()
        project = table(tomllib.loads(content.decode("utf-8")).get("project"), "project")
    except (OSError, ValueError) as exc:
        raise MetadataError(f"Cannot read editable project at {directory}: {exc}") from exc
    name, version = project.get("name"), project.get("version")
    if not isinstance(name, str) or not isinstance(version, str):
        raise MetadataError("--editable requires a static project.name and project.version.")
    try:
        Version(version)
    except InvalidVersion as exc:
        raise MetadataError(f"Invalid editable project version: {version}") from exc
    dynamic = project.get("dynamic", [])
    if not isinstance(dynamic, list) or not all(isinstance(item, str) for item in cast(list[object], dynamic)):
        raise MetadataError("project.dynamic must be a list of strings.")
    if set(cast(list[str], dynamic)) & {"dependencies", "optional-dependencies", "version"}:
        raise MetadataError("--editable requires static project dependencies and optional-dependencies.")
    name = canonicalize_name(name)
    requirements = map(Requirement, packages)
    requirement = next((item for item in requirements if canonicalize_name(item.name) == name), None)
    if requirement is None:
        raise MetadataError(f"--editable requires the selected example to depend on its own package: {name}.")
    if not requirement.specifier.contains(version, prereleases=True):
        raise MetadataError(f"Local editable version {version} does not satisfy {requirement}.")
    extras = tuple(sorted(canonicalize_name(extra) for extra in requirement.extras))
    declared = table(project.get("optional-dependencies", {}), "project.optional-dependencies")
    if missing := set(extras) - {canonicalize_name(extra) for extra in declared}:
        raise MetadataError(f"Local editable project {name} does not declare extras: {', '.join(sorted(missing))}.")
    return EditableProject(str(directory), name, version, extras, hashlib.sha256(content).hexdigest())


def editable_uri(project: EditableProject) -> str:
    """Encode a directory as a file URI, including spaces or Windows drive letters."""
    return Path(project.path).as_uri()


def check_editable_source(project: EditableProject) -> None:
    """Reject missing or changed packaging metadata; ordinary code edits remain live."""
    try:
        digest = hashlib.sha256((Path(project.path) / PYPROJECT).read_bytes()).hexdigest()
    except OSError as exc:
        raise StateError(f"Editable source is unavailable: {project.path}. Re-provision the checkout.") from exc
    if digest != project.pyproject_sha256:
        raise StateError(f"Editable metadata changed at {project.path}. Re-run provision --editable.")

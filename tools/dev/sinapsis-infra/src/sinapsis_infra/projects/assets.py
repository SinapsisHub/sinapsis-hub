"""Stage only declared files, preserving graph-relative paths."""

import hashlib
import re
import tempfile
from pathlib import Path
from urllib.parse import quote

from sinapsis_infra.core.errors import MetadataError
from sinapsis_infra.projects.discovery import RAW, Project, fetch
from sinapsis_infra.projects.examples import Example


def asset_path(value: str) -> Path:
    """Use portable relative file names, including on Windows."""
    if any(
        not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_. -]*", part) or part.endswith((" ", "."))
        for part in value.split("/")
    ):
        raise MetadataError(f"Invalid application file path: {value!r}")
    return Path(value)


def input_names(example: Example) -> tuple[str, ...]:
    """Return precisely the files declared by the selected demo variant."""
    if not example.config:
        raise MetadataError("Agent examples require a YAML config")
    names = tuple(dict.fromkeys((example.config, *example.assets)))
    if len(names) > 128:
        raise MetadataError("Too many application assets")
    for name in names:
        asset_path(name)
    return names


def stage(project: Project, example: Example, cache: Path, destination: Path) -> Path:
    """Populate a fresh workspace from local files or a commit-specific cache."""
    names = input_names(example)
    for name in names:
        relative = asset_path(name)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if project.revision:
            if not re.fullmatch("[0-9a-f]{40}", project.revision) or not project.path.startswith(
                f"{RAW}/{project.revision}/"
            ):
                raise MetadataError("Expected an immutable catalog source")
            url = project.path.rsplit("/", 1)[0] + "/" + quote(name, safe="/")
            cache.mkdir(parents=True, exist_ok=True)
            source = cache / hashlib.sha256(url.encode()).hexdigest()
            if not source.exists():
                body = fetch(url)
                with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
                    tmp.write(body)
                Path(tmp.name).replace(source)
        else:
            root = Path(project.path).resolve().parent
            source = (root / relative).resolve()
            if not source.is_relative_to(root):
                raise MetadataError(f"Asset escapes project: {name}")
        if not source.is_file() or source.is_symlink():
            raise MetadataError(f"Missing application file: {name}")
        with target.open("xb") as output:
            output.write(source.read_bytes())
    return destination / names[0]


def verify_staged_inputs(example: Example, root: Path) -> None:
    """Check all catalog inputs after publishing the local workspace."""
    for name in input_names(example):
        path = root / asset_path(name)
        try:
            if path.is_symlink() or not path.is_file():
                raise OSError("Expected regular file")
            with path.open("rb") as stream:
                stream.read(1)
        except OSError:
            raise MetadataError(f"Staged application input missing or unreadable: {name}") from None


def project_input(project: Project, cache: Path) -> Path:
    """Retrieve packaging inputs at the same immutable revision as the example."""
    if project.revision is None:
        return Path(project.path).resolve()
    if not re.fullmatch("[0-9a-f]{40}", project.revision) or not project.path.startswith(f"{RAW}/{project.revision}/"):
        raise MetadataError("Expected an immutable catalog source")
    from urllib.error import HTTPError

    directory = cache / hashlib.sha256(project.path.encode()).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("pyproject.toml", "uv.lock", "uv.toml"):
        target = directory / name
        if target.is_symlink():
            raise MetadataError("Unexpected symlink in project metadata cache")
        if target.is_file():
            continue
        try:
            body = fetch(project.path.rsplit("/", 1)[0] + "/" + name)
        except MetadataError as exc:
            if name != "pyproject.toml" and isinstance(exc.__cause__, HTTPError) and exc.__cause__.code == 404:
                continue
            raise
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
            pending = Path(stream.name)
            stream.write(body)
        try:
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)
    return directory / "pyproject.toml"

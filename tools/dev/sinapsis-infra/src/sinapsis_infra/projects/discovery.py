"""Discover local projects or read a generated catalog at one GitHub revision."""

import json
import os
import re
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import quote

from packaging.utils import canonicalize_name

from sinapsis_infra.core.errors import MetadataError
from sinapsis_infra.projects.examples import Example, load_examples, read_document
from sinapsis_infra.projects.metadata import PYPROJECT, load_metadata, table
from sinapsis_infra.provisioning.resolution import parse_requirement

APPLICATIONS = "applications"
PACKAGES = "packages/python"
REPOSITORY = "SinapsisHub/sinapsis-hub"
CATALOG = "catalog.json"
GITHUB_API = f"https://api.github.com/repos/{REPOSITORY}"
RAW = f"https://raw.githubusercontent.com/{REPOSITORY}"
MAX_METADATA_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class Project:
    """Discovered project and its validated examples."""

    path: str
    kind: str
    examples: tuple[Example, ...]
    revision: str | None = None


def classify(path: Path) -> str:
    """Classify by hub layout, including nested package categories."""
    if path.parent.name == APPLICATIONS:
        return "application"
    if any(parent.name == "python" and parent.parent.name == "packages" for parent in path.parents):
        return "package"
    return "project"


def project_at(path: Path) -> Project:
    """Read a local project file."""
    return Project(str(path.resolve()), classify(path.parent), load_examples(path))


@dataclass(frozen=True, slots=True)
class DiscoveryConstants:
    """Directories that cannot contain repository package roots."""

    ignored: frozenset[str] = frozenset({"venv", "build", "dist", "__pycache__", "node_modules"})


_DISCOVERY = DiscoveryConstants()


def package_projects(directory: Path) -> tuple[Path, ...]:
    """Walk category directories, pruning build output and nested project examples."""
    projects: list[Path] = []
    if directory.is_symlink():
        return ()
    for current, directories, files in os.walk(directory, followlinks=False):
        parent = Path(current)
        if parent != directory and PYPROJECT in files:
            manifest = parent / PYPROJECT
            if not manifest.is_symlink():
                projects.append(manifest)
            directories.clear()
            continue
        directories[:] = sorted(
            name
            for name in directories
            if not name.startswith(".") and name not in _DISCOVERY.ignored and not (parent / name).is_symlink()
        )
    return tuple(projects)


def hub_projects(root: Path) -> tuple[Path, ...]:
    """Enumerate application roots and flat or nested Python package roots."""
    applications = tuple(
        path
        for path in root.glob(f"{APPLICATIONS}/*/{PYPROJECT}")
        if not path.is_symlink() and not path.parent.is_symlink()
    )
    return tuple(sorted((*applications, *package_projects(root / PACKAGES))))


def project_metadata_paths(
    project: Project, requirements: tuple[str, ...], explicit: tuple[str, ...]
) -> tuple[str, ...]:
    """Discover metadata for selected distributions beside a local Hub project.

    Explicit metadata wins. Projects without infrastructure declarations are
    ordinary Python dependencies and are left to uv. Remote metadata is not
    treated as a local filesystem path.
    """
    if project.revision is not None:
        return explicit
    path = Path(project.path).resolve()
    candidates = (path,)
    for parent in path.parents:
        if (parent / APPLICATIONS).is_dir() or (parent / PACKAGES).is_dir():
            candidates = (*candidates, *hub_projects(parent))
            break
    wanted = {canonicalize_name(parse_requirement(item).name) for item in requirements}
    supplied = {canonicalize_name(load_metadata(Path(item)).name) for item in explicit}
    found: dict[str, str] = {}
    for candidate in dict.fromkeys(candidates):
        if not candidate.is_file():
            continue
        document = read_document(candidate)
        name = table(document.get("project", {}), "project").get("name")
        if not isinstance(name, str):
            continue
        key = canonicalize_name(name)
        if key not in wanted or key in supplied:
            continue
        sinapsis = table(table(document.get("tool", {}), "tool").get("sinapsis", {}), "tool.sinapsis")
        if "infra" not in sinapsis:
            continue
        if key in found:
            raise MetadataError(f"Duplicate local infrastructure metadata for {key}; select --metadata")
        found[key] = str(candidate.resolve())
    return (*explicit, *found.values())


def local_projects(cwd: Path, explicit: Path | None = None) -> tuple[Project, ...]:
    """Find the nearest project and repository peers without walking unrelated trees."""
    if explicit is not None:
        path = explicit / PYPROJECT if explicit.is_dir() else explicit
        return (project_at(path),)
    cwd = cwd.resolve()
    nearest: Project | None = None
    for directory in (cwd, *cwd.parents):
        path = directory / PYPROJECT
        if nearest is None and path.is_file():
            nearest = project_at(path)
        if (directory / APPLICATIONS).is_dir() or (directory / PACKAGES).is_dir():
            others = tuple(
                project_at(p) for p in hub_projects(directory) if nearest is None or str(p.resolve()) != nearest.path
            )
            return ((nearest,) if nearest else ()) + others
    return (nearest,) if nearest else ()


def local_match(projects: tuple[Project, ...], name: str | None, cwd: Path) -> Project | None:
    """Prefer the nearest project; reject ambiguous names elsewhere."""
    matches = [p for p in projects if any(name is None or e.name == name for e in p.examples)]
    if not matches:
        return None
    nearest = next((p for p in matches if cwd.resolve().is_relative_to(Path(p.path).parent)), None)
    if nearest:
        return nearest
    if len(matches) != 1:
        raise MetadataError(f"Ambiguous example {name!r}; select --example-file")
    return matches[0]


def fetch(url: str) -> bytes:
    """Read bounded public metadata without executing it or sending credentials."""
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "sinapsis-infra"})
        with urllib.request.urlopen(request, timeout=20) as response:
            content = response.read(MAX_METADATA_BYTES + 1)
    except (OSError, urllib.error.URLError) as exc:
        raise MetadataError(f"Cannot fetch public Sinapsis metadata: {url}: {exc}") from exc
    if len(content) > MAX_METADATA_BYTES:
        raise MetadataError(f"Remote metadata exceeds size limit: {url}")
    return content


def json_table(content: bytes, context: str) -> dict[str, object]:
    """Decode a remote JSON object."""
    try:
        return table(json.loads(content), context)
    except (ValueError, UnicodeError) as exc:
        raise MetadataError(f"Invalid {context}: {exc}") from exc


def remote_revision(ref: str) -> str:
    """Resolve a branch/tag to a fixed commit before fetching any files."""
    result = json_table(fetch(f"{GITHUB_API}/commits/{quote(ref, safe='')}"), "GitHub commit")
    sha = result.get("sha")
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise MetadataError("GitHub did not return a commit SHA")
    return sha


def catalog_entries(content: bytes) -> tuple[dict[str, object], ...]:
    """Validate catalog paths and globally unique example IDs."""
    catalog = json_table(content, "catalog")
    entries = catalog.get("entries")
    if catalog.get("schema_version") != 1 or not isinstance(entries, list):
        raise MetadataError("Unsupported or invalid public catalog")
    seen: set[str] = set()
    result: list[dict[str, object]] = []
    for raw in entries:
        item = table(raw, "catalog entry")
        name, path, kind = item.get("name"), item.get("path"), item.get("kind")
        if not isinstance(name, str) or not name or name in seen or not isinstance(path, str):
            raise MetadataError("Invalid or duplicate catalog entry")
        parts = PurePosixPath(path).parts
        if (
            not re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+", path)
            or ".." in parts
            or "." in path.split("/")
            or not (
                (kind == "application" and len(parts) == 2 and parts[0] == APPLICATIONS)
                or (kind == "package" and len(parts) >= 3 and parts[:2] == ("packages", "python"))
            )
        ):
            raise MetadataError(f"Invalid catalog project path: {path}")
        seen.add(name)
        result.append(item)
    return tuple(result)


def remote_catalog(ref: str = "main") -> tuple[str, tuple[dict[str, object], ...]]:
    """Read the official catalog at an immutable repository revision."""
    sha = remote_revision(ref)
    return sha, catalog_entries(fetch(f"{RAW}/{sha}/{CATALOG}"))


def remote_project(name: str, ref: str = "main") -> Project:
    """Fetch only project metadata for provisioning published dependencies."""
    sha, entries = remote_catalog(ref)
    match = next((item for item in entries if item["name"] == name), None)
    if match is None:
        raise MetadataError(f"Example {name!r} not found in the public catalog")
    url = f"{RAW}/{sha}/{match['path']}/{PYPROJECT}"
    with tempfile.TemporaryDirectory(prefix="sinx-metadata-") as work:
        path = Path(work) / PYPROJECT
        path.write_bytes(fetch(url))
        examples = load_examples(path)
    if not any(e.name == name for e in examples):
        raise MetadataError(f"Catalog entry {name!r} does not match its project metadata")
    return Project(url, str(match["kind"]), examples, sha)


def discover(
    name: str | None,
    explicit: Path | None = None,
    ref: str | None = None,
    cwd: Path | None = None,
    *,
    local_only: bool = False,
) -> Project:
    """Resolve an explicit/local project first, then the public catalog."""
    cwd = cwd or Path.cwd()
    if local_only and ref is not None:
        raise MetadataError("--editable cannot be used with a remote --ref.")
    if ref is not None and explicit is not None:
        raise MetadataError("--ref and --example-file cannot be combined")
    if ref is None:
        if explicit is None:
            for directory in (cwd.resolve(), *cwd.resolve().parents):
                path = directory / PYPROJECT
                if path.is_file():
                    nearest = project_at(path)
                    if any(name is None or e.name == name for e in nearest.examples):
                        return nearest
                    break
        project = local_match(local_projects(cwd, explicit), name, cwd)
        if project is not None:
            return project
        if explicit is not None:
            raise MetadataError(f"Example {name!r} not found in {explicit}")
    if local_only:
        raise MetadataError("--editable requires a local example; use --source PATH or run inside the checkout.")
    if name is None:
        raise MetadataError("Select an example name; use sinx-infra list to discover examples")
    return remote_project(name, ref or "main")


def generate_catalog(root: Path) -> dict[str, object]:
    """Generate a discovery index from project files, not handwritten metadata."""
    entries: list[dict[str, object]] = []
    for path in hub_projects(root):
        project = project_at(path)
        for name in sorted({example.name for example in project.examples}):
            variants = [example for example in project.examples if example.name == name]
            entries.append(
                {
                    "name": name,
                    "kind": project.kind,
                    "path": path.parent.relative_to(root).as_posix(),
                    "variants": [e.variant for e in variants if e.variant is not None],
                    "default_variant": next((e.variant for e in variants if e.default), None),
                }
            )
    result = {"schema_version": 1, "entries": entries}
    catalog_entries(json.dumps(result).encode())
    return result

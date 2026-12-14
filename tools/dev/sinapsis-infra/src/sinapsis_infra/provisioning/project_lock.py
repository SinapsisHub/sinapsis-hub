"""Derive an execution project and let uv own its complete dependency graph."""

import hashlib
import re
import shutil
import tempfile
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

import tomlkit
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name, parse_wheel_filename
from sinapsis.logging import sinapsis_logger

from sinapsis_infra.core.commands import Runner, checked
from sinapsis_infra.core.constants import RESOLVE_TIMEOUT, UV, default_root
from sinapsis_infra.core.errors import CommandError, MetadataError, StateError
from sinapsis_infra.core.models import ProvisionPlan, ProvisionRequest
from sinapsis_infra.projects.metadata import PYPROJECT
from sinapsis_infra.provisioning.indexes import effective_indexes, registry_command
from sinapsis_infra.runtimes.llama_cpp.provider import LLAMA_INDEX
from sinapsis_infra.runtimes.spec import ProviderSpec, incompatible
from sinapsis_infra.runtimes.torch import TORCH_INDEX

PROJECT_DIRECTORY = "execution-project"
PROJECT_LOCK_FILE = "uv.lock"
PORTABLE_LOCK_FILE = "pylock.toml"
WHEEL_DIRECTORY = "wheels"
PROJECT_NAME = "sinapsis-infra-runtime"
_SHA256 = re.compile(r"[0-9a-f]{64}")


def file_digest(path: Path) -> str:
    """Hash an artifact without loading it into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def wheel_relative(path: Path) -> Path:
    """Use portable content-addressed locations in uv's generated project."""
    if not _SHA256.fullmatch(path.parent.name) or path.suffix != ".whl":
        raise MetadataError("Invalid cached wheel identity")
    return Path(WHEEL_DIRECTORY, path.parent.name, path.name)


def copy_wheel(source: Path, destination: Path) -> Path:
    """Verify the trusted cache entry before copying it into a build context."""
    relative = wheel_relative(source)
    if source.is_symlink() or not source.is_file() or file_digest(source) != relative.parent.name:
        raise StateError(f"Cached wheel changed or disappeared: {source.name}")
    target = destination / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return relative


def project_options(options: tuple[str, ...], *, allow_editable: bool = False) -> tuple[str, ...]:
    """Adapt existing provider options to uv's project command interface.

    Ordinary requirements use the project's settings and uv's normal defaults.
    Only accelerator-provider settings need translation from the pip interface.
    """
    result: list[str] = []
    iterator = iter(options)
    for key in iterator:
        value = next(iterator, None)
        if value is None:
            raise MetadataError(f"Incomplete provider option: {key}")
        if key == "--torch-backend":
            result.extend(("--index", f"{TORCH_INDEX}/{value}"))
        elif key == "--no-binary":
            result.extend(("--no-binary-package", value))
        elif key in {"--index", "--config-settings-package"}:
            result.extend((key, value))
        else:
            raise MetadataError(f"Unsupported uv project provider option: {key}")
    if "--no-binary" not in options and not allow_editable:
        result.append("--no-build")
    # uv lock may need source metadata for explicitly allowed providers. At
    # installation the rest of the graph is independently restricted to wheels.
    return tuple(result)


def source_build_names(options: tuple[str, ...]) -> set[str]:
    """Names explicitly permitted by an existing provider to build from source."""
    return {canonicalize_name(options[i + 1]) for i, key in enumerate(options) if key == "--no-binary"}


def project_sync_options(plan: ProvisionPlan) -> tuple[str, ...]:
    """Preserve provider policies when syncing a frozen native uv lock."""
    options = project_options(plan.uv_options, allow_editable=plan.editable is not None)
    permitted = source_build_names(plan.uv_options)
    if plan.editable is not None:
        permitted.add(plan.editable.name)
    if not permitted:
        return options
    lock = tomllib.loads(plan.project_lock or "")
    names = {canonicalize_name(item["name"]) for item in lock.get("package", [])}
    return (
        *options,
        *(part for name in sorted(names - permitted - {PROJECT_NAME}) for part in ("--no-build-package", name)),
    )


def environment_marker(plan: ProvisionPlan) -> str:
    """Restrict the derived lock to the selected OS, architecture and Python."""
    platform = {"linux": "linux", "macos": "darwin", "windows": "win32"}[plan.target.os]
    if plan.target.os == "windows":
        machine = "AMD64" if plan.target.architecture == "amd64" else "ARM64"
    elif plan.target.architecture == "amd64":
        machine = "x86_64"
    else:
        machine = "arm64" if plan.target.os == "macos" else "aarch64"
    version = plan.python.split(".")
    python = "python_full_version" if len(version) == 3 else "python_version"
    return f"sys_platform == '{platform}' and platform_machine == '{machine}' and {python} == '{plan.python}'"


def validate_url(value: str) -> None:
    """Never persist untrusted transport or embedded registry credentials."""
    url = urlsplit(value)
    if url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise MetadataError("Managed project locks require credential-free HTTPS artifact and index URLs")


def validate_configuration(value: object) -> None:
    """Reject credential-bearing URL configuration before writing a manifest."""
    if isinstance(value, dict):
        for item in value.values():
            validate_configuration(item)
    elif isinstance(value, list):
        for item in value:
            validate_configuration(item)
    elif isinstance(value, str) and "://" in value:
        validate_url(value)


def selected_project_requirements(document: dict, packages: tuple[str, ...]) -> list[str]:
    """Retain root declarations, so uv can apply the real project's source settings.

    This is not a transitive dependency walk. Published/wheel metadata and uv
    remain responsible for all dependency relationships and compatibility.
    """
    project = document["project"]
    name = canonicalize_name(project["name"])
    selected = {
        canonicalize_name(extra)
        for raw in packages
        for req in (Requirement(raw),)
        if canonicalize_name(req.name) == name
        for extra in req.extras
    }
    result = list(project.get("dependencies", []))
    for extra, requirements in project.get("optional-dependencies", {}).items():
        if canonicalize_name(extra) in selected:
            result.extend(requirements)
    return result


def derived_manifest(
    plan: ProvisionPlan,
    request: ProvisionRequest,
    spec: ProviderSpec,
    packages: tuple[str, ...],
    project: Path,
    directory: Path,
) -> str:
    """Build a real virtual uv execution project without modifying the checkout."""
    original = tomllib.loads(project.read_text(encoding="utf-8"))
    configuration = original.get("tool", {}).get("uv", {})
    if (project.parent / "uv.toml").is_file():
        # uv.toml has precedence for settings in the project directory.
        configuration = {**configuration, **tomllib.loads((project.parent / "uv.toml").read_text(encoding="utf-8"))}
    if "workspace" in configuration:
        raise MetadataError("Launch requires a standalone application project, not a uv workspace root")
    configuration = dict(configuration)
    validate_configuration(configuration)
    effective_indexes(request, configuration)
    configuration["package"] = False
    # Existing project constraints must not be silently widened. Intersect any
    # user-provided environment branches with the concrete target.
    marker = environment_marker(plan)
    environments = configuration.get("environments", [])
    configuration["environments"] = [f"({item}) and ({marker})" for item in environments] or [marker]
    configuration.pop("default-groups", None)
    sources = dict(configuration.get("sources", {}))
    requirements = list(
        dict.fromkeys((*selected_project_requirements(original, packages), *packages, *spec.requirements))
    )
    # Explicit trusted local wheels participate in the SAME uv resolution. Do
    # not copy source modules, flatten their dependency lists or install --no-deps.
    for raw in request.local_wheels:
        wheel = Path(raw)
        name, _, _, _ = parse_wheel_filename(wheel.name)
        if name in sources:
            # An explicit development override replaces this project's source for the same name.
            sources.pop(name)
        sources[name] = {"path": copy_wheel(wheel, directory).as_posix()}
        if not any(canonicalize_name(Requirement(value).name) == name for value in requirements):
            requirements.append(name)
    if plan.editable is not None:
        sources[plan.editable.name] = {"path": plan.editable.path, "editable": True}
    # Path/git workspace sources not explicitly selected cannot be transported
    # safely to the application image. Fail before executing arbitrary builds.
    explicit = {canonicalize_name(parse_wheel_filename(Path(value).name)[0]) for value in request.local_wheels}
    if plan.editable is not None:
        explicit.add(plan.editable.name)
    for name, value in sources.items():
        entries = value if isinstance(value, list) else [value]
        if canonicalize_name(name) not in explicit and any(
            any(key in item for key in ("path", "git", "workspace")) for item in entries
        ):
            raise MetadataError(f"Select local source {name} explicitly when launching this project")
    if sources:
        configuration["sources"] = sources
    python = original["project"].get("requires-python", ">=3.13")
    payload = {
        "project": {"name": PROJECT_NAME, "version": "0", "requires-python": python, "dependencies": requirements},
        "tool": {"uv": configuration},
    }
    return tomlkit.dumps(payload)


def validate_native_lock(lock: str, plan: ProvisionPlan, directory: Path, spec: ProviderSpec) -> None:
    """Validate transport and hashes, leaving graph resolution to uv itself."""
    data = tomllib.loads(lock)
    if data.get("version") != 1 or not isinstance(data.get("package"), list):
        raise MetadataError("Unsupported uv lockfile format")
    for package in data["package"]:
        name = canonicalize_name(package["name"])
        source = package["source"]
        if name == PROJECT_NAME and source == {"virtual": "."}:
            continue
        if plan.editable and name == plan.editable.name and "editable" in source:
            if Path(source["editable"]).resolve() != Path(plan.editable.path):
                # uv may express the path relative to its execution project.
                if (directory / source["editable"]).resolve() != Path(plan.editable.path):
                    raise MetadataError("Unexpected editable dependency in uv lock")
            continue
        if "path" in source:
            relative = Path(source["path"])
            if relative.is_absolute() or relative != wheel_relative(relative) or ".." in relative.parts:
                raise MetadataError(f"Unexpected local source for {name}")
            artifact = directory / relative
            if not artifact.is_file() or file_digest(artifact) != relative.parent.name:
                raise MetadataError(f"Unverified local wheel for {name}")
        elif "registry" in source:
            validate_url(source["registry"])
        elif "url" in source:
            validate_url(source["url"])
        else:
            raise MetadataError(f"Unsupported locked source for {name}")
        artifacts = [*package.get("wheels", []), *([package["sdist"]] if "sdist" in package else [])]
        if not artifacts:
            raise MetadataError(f"uv did not lock artifacts for {name}")
        for artifact in artifacts:
            if "url" in artifact:
                validate_url(artifact["url"])
            if not re.fullmatch(r"sha256:[a-f0-9]{64}", artifact.get("hash", "")):
                raise MetadataError(f"Missing artifact SHA-256 for {name}")
        if name == "llama-cpp-python" and not spec.llama_source:
            expected = next((value for value in spec.uv_options if value.startswith(LLAMA_INDEX + "/")), None)
            if expected and source.get("registry", "").rstrip("/") != expected.rstrip("/"):
                raise incompatible("uv did not select the required llama.cpp binding index")


def resolve_project_lock(
    runner: Runner, plan: ProvisionPlan, request: ProvisionRequest, spec: ProviderSpec, packages: tuple[str, ...]
) -> tuple[str, str, str]:
    """Resolve a derived environment with uv.lock as the seed, without changing it."""
    if not request.project_file:
        raise MetadataError("Missing application project file")
    project = Path(request.project_file)
    # uv records editable sources relative to the execution project. Resolve
    # at the same directory depth as the final venv to keep references valid.
    parent = None
    if plan.editable is not None:
        parent = (Path(request.native_state_root) if request.native_state_root else default_root()).resolve() / "venvs"
        parent.mkdir(parents=True, exist_ok=True)
        if Path(plan.editable.path).is_relative_to(parent):
            raise MetadataError("Editable sources must be outside the managed venv cache")
    with tempfile.TemporaryDirectory(prefix="sinx-project-", dir=parent) as work:
        directory = Path(work)
        if plan.editable is not None:
            directory = directory / PROJECT_DIRECTORY
            directory.mkdir()
        manifest = derived_manifest(plan, request, spec, packages, project, directory)
        (directory / PYPROJECT).write_text(manifest, encoding="utf-8")
        existing = project.parent / PROJECT_LOCK_FILE
        if existing.is_file():
            shutil.copyfile(existing, directory / PROJECT_LOCK_FILE)
        # --directory selects the real derived uv project. Normal uv user and
        # environment configuration is deliberately NOT disabled.
        prefix = (UV, "--directory", str(directory))
        entries = tomllib.loads(manifest)["tool"]["uv"]["index"]
        try:
            result = registry_command(
                runner,
                (
                    *prefix,
                    "lock",
                    "--no-python-downloads",
                    *project_options(spec.uv_options, allow_editable=plan.editable is not None),
                ),
                entries,
                timeout=RESOLVE_TIMEOUT,
            )
        except CommandError as exc:
            raise incompatible(f"Application uv lock failed: {exc}") from exc
        # Keep the exact native lock for installation; PEP 751 export is used
        # only as a machine-readable version/marker view for existing checks.
        from sinapsis_infra.provisioning.resolution import validate_resolver_diagnostics

        validate_resolver_diagnostics(result.stderr)
        lock = (directory / PROJECT_LOCK_FILE).read_text(encoding="utf-8")
        validate_native_lock(lock, plan, directory, spec)
        checked(
            runner,
            (
                *prefix,
                "export",
                "--frozen",
                "--no-dev",
                "--no-emit-project",
                "--no-header",
                "--format",
                "pylock.toml",
                "--output-file",
                str(directory / PORTABLE_LOCK_FILE),
            ),
            timeout=RESOLVE_TIMEOUT,
        )
        exported = (directory / PORTABLE_LOCK_FILE).read_text(encoding="utf-8")
        sinapsis_logger.debug("Resolved execution project for {}", plan.target.platform)
        return manifest, lock, exported


def write_project(directory: Path, plan: ProvisionPlan, wheel_root: Path | None) -> Path:
    """Materialise the exact resolved project and its portable wheel references."""
    if plan.project_manifest is None or plan.project_lock is None:
        raise StateError("Missing resolved uv project")
    destination = directory / PROJECT_DIRECTORY
    destination.mkdir()
    (destination / PYPROJECT).write_text(plan.project_manifest, encoding="utf-8")
    (destination / PROJECT_LOCK_FILE).write_text(plan.project_lock, encoding="utf-8")
    for item in tomllib.loads(plan.project_lock).get("package", []):
        source = item.get("source", {})
        if "editable" in source and item["name"] != PROJECT_NAME:
            if plan.editable is None or (destination / source["editable"]).resolve() != Path(plan.editable.path):
                raise StateError("Editable source no longer matches the locked project path")
        if "path" in source:
            relative = Path(source["path"])
            if wheel_root is None or relative.is_absolute() or relative != wheel_relative(relative):
                raise StateError("Missing managed wheel cache for execution project")
            copy_wheel(wheel_root / relative, destination)
    return destination

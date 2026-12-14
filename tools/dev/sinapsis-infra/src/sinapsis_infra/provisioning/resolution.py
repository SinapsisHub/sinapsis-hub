"""Resolve local declarations and lock concrete Python artifacts using uv."""

import re
import tempfile
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name

from sinapsis.logging import sinapsis_logger

from sinapsis_infra.core.commands import Runner
from sinapsis_infra.core.constants import PYPI_INDEX, RESOLVE_TIMEOUT, UV
from sinapsis_infra.core.errors import CommandError, CompatibilityError, MetadataError
from sinapsis_infra.projects.metadata import PackageMetadata, Requirements, load_metadata
from sinapsis_infra.core.models import Acceleration, Backend, Capability, EditableProject, ProvisionRequest, Target
from sinapsis_infra.projects.editable import check_editable_source, editable_uri
from sinapsis_infra.runtimes.providers import APPLE_ALIASES
from sinapsis_infra.provisioning.indexes import REGISTRY, effective_indexes, index_arguments, registry_command
from sinapsis_infra.runtimes.llama_cpp.provider import LLAMA_INDEX
from sinapsis_infra.runtimes.spec import ProviderSpec, incompatible

# Outside extras, commas introducing another name are separators, not version specifiers.
PACKAGE_SEPARATOR = re.compile(r",\s*(?=[a-zA-Z0-9_])")
MISSING_EXTRA = re.compile(r"does not have an extra named", re.IGNORECASE)


def split_packages(groups: tuple[str, ...]) -> tuple[str, ...]:
    """Parse repeated requirements or comma-separated bare package requirements."""
    result: list[str] = []
    for group in groups:
        start = depth = 0
        for index, char in enumerate(group):
            if char == "[":
                depth += 1
            elif char == "]":
                depth -= 1
            elif char == "," and depth == 0 and PACKAGE_SEPARATOR.match(group, index):
                result.append(group[start:index].strip())
                start = index + 1
        result.append(group[start:].strip())
    return tuple(str(parse_requirement(value)) for value in result)


def parse_requirement(value: str) -> Requirement:
    """Accept published package requirements, not URLs, shell input or local paths."""
    try:
        requirement = Requirement(value)
    except InvalidRequirement as exc:
        raise MetadataError(f"Invalid package requirement: {value!r}") from exc
    if requirement.url or requirement.marker:
        raise MetadataError(
            "Top-level requirements must be published names with optional extras and version constraints; URLs and markers are not supported."
        )
    return requirement


def metadata_catalog(paths: tuple[str, ...]) -> dict[str, PackageMetadata]:
    """Read only explicitly supplied local declarations; no registry lookup."""
    result: dict[str, PackageMetadata] = {}
    for path in paths:
        value = load_metadata(Path(path))
        key = canonicalize_name(value.name)
        if key in result:
            raise MetadataError(f"Duplicate local infrastructure metadata for {key}")
        result[key] = value
    return result


def pin_metadata_requirement(item: str, metadata: PackageMetadata) -> str:
    """Match a published requirement to the version its local metadata describes."""
    requirement = parse_requirement(item)
    name = canonicalize_name(requirement.name)
    if not metadata.enabled:
        raise incompatible(f"Local provisioning is disabled for {name}.")
    if metadata.version is None:
        raise MetadataError(f"Local metadata for {name} must declare a concrete project.version.")
    if not requirement.specifier.contains(metadata.version, prereleases=True):
        raise MetadataError(f"Requested {item} conflicts with local metadata version {metadata.version}.")
    extras = f"[{','.join(sorted(requirement.extras))}]" if requirement.extras else ""
    return f"{name}{extras}=={metadata.version}"


def merge_package_requirements(items: tuple[str, ...]) -> tuple[str, ...]:
    """Union extras and intersect version constraints for each distribution.

    uv remains responsible for determining whether the combined constraints
    are satisfiable. Names use canonical Python packaging normalization.
    """
    merged: dict[str, Requirement] = {}
    for item in items:
        requirement = parse_requirement(item)
        name = canonicalize_name(requirement.name)
        extras = {canonicalize_name(extra) for extra in requirement.extras}
        if previous := merged.get(name):
            previous.extras.update(extras)
            previous.specifier &= requirement.specifier
        else:
            requirement.name = name
            requirement.extras = extras
            merged[name] = requirement
    return tuple(str(merged[name]) for name in sorted(merged))


def package_requirements(request: ProvisionRequest, catalog: dict[str, PackageMetadata]) -> tuple[str, ...]:
    """Resolve application requirements without weakening the legacy Sinapsis-only flag."""
    legacy = split_packages(request.packages)
    for item in legacy:
        name = canonicalize_name(parse_requirement(item).name)
        if not name.startswith("sinapsis-"):
            raise MetadataError(f"--sinapsis-packages accepts Sinapsis distributions only: {name}")
    result: list[str] = []
    for item in dict.fromkeys((*legacy, *request.example_requirements)):
        name = canonicalize_name(parse_requirement(item).name)
        metadata = catalog.get(name)
        if metadata is not None:
            item = pin_metadata_requirement(item, metadata)
        elif name.startswith("sinapsis-"):
            if item in legacy and request.packages_auto and not request.dependencies:
                raise MetadataError(
                    f"No local infrastructure metadata for {name}. Supply --metadata PATH or use --no-discovery with explicit infrastructure."
                )
            sinapsis_logger.warning(
                "No local metadata for {}; using declared requirements. Local support is not certified.", name
            )
        result.append(item)
    return merge_package_requirements(tuple(result))


def selected_requirements(packages: tuple[str, ...], catalog: dict[str, PackageMetadata]) -> tuple[Requirements, ...]:
    """Collect package and selected-extra constraints for locally known distributions."""
    result: list[Requirements] = []
    for value in packages:
        requirement = parse_requirement(value)
        metadata = catalog.get(canonicalize_name(requirement.name))
        if not metadata:
            continue
        if not metadata.enabled:
            raise incompatible(f"Local provisioning is disabled for {metadata.name}.")
        if metadata.version is None or not requirement.specifier.contains(metadata.version, prereleases=True):
            raise MetadataError(f"Local metadata version does not match {value}.")
        result.append(metadata.requirements)
        for extra, constraints in metadata.extras:
            if canonicalize_name(extra) in {canonicalize_name(v) for v in requirement.extras}:
                result.append(constraints)
    return tuple(result)


def combine_requirements(
    request: ProvisionRequest, declarations: tuple[Requirements, ...], backend: Backend
) -> tuple[tuple[Capability, ...], frozenset[Acceleration]]:
    """Intersect backend/accelerator constraints and union capability requirements."""
    allowed = set(Acceleration) - {Acceleration.AUTO, Acceleration.METAL, Acceleration.MPS}
    dependencies = set(request.dependencies)
    declarations = (*declarations, Requirements((), request.supported_accelerators, request.supported_backends))
    for requirement in declarations:
        if backend not in requirement.backends:
            raise incompatible(f"A selected package does not support {backend}.")
        dependencies.update(requirement.dependencies)
        if "any" not in requirement.accelerators:
            allowed &= {
                Acceleration.APPLE if Acceleration(value) in APPLE_ALIASES else Acceleration(value)
                for value in requirement.accelerators
            }
    return tuple(sorted(dependencies)), frozenset(allowed)


def uv_platform(target: Target) -> str:
    """Map to a supported uv cross-resolution target; Docker uses Debian trixie."""
    machine = "x86_64" if target.architecture == "amd64" else "aarch64"
    suffix = {"linux": "manylinux_2_28", "windows": "pc-windows-msvc", "macos": "apple-darwin"}
    return f"{machine}-{suffix[target.os]}"


def binary_policy(options: tuple[str, ...]) -> tuple[str, ...]:
    """Permit source only for the explicitly named package shims/builds."""
    if "--no-binary" in options:
        return ("--only-binary", ":all:")
    return ("--no-build",)


def expected_llama_index(spec: ProviderSpec) -> str | None:
    """Identify the explicit binding wheel index, if this is a wheel profile."""
    if Capability.LLAMA_CPP not in spec.capabilities or spec.llama_source:
        return None
    return next((value for value in spec.uv_options if value.startswith(LLAMA_INDEX + "/")), None)


def verify_llama_index(lock: str, expected: str) -> None:
    """Reject CPU/default-index fallback when a specific binding wheel is required."""
    current: str | None = None
    source: str | None = None
    for line in lock.splitlines():
        if line and not line[0].isspace() and not line.startswith(("#", "--")):
            current = line.split("==", 1)[0].split("[", 1)[0]
        elif current == Capability.LLAMA_CPP.value and line.strip().startswith("# from "):
            source = line.strip().removeprefix("# from ")
            break
    if source is None or source.rstrip("/") != expected.rstrip("/"):
        raise incompatible(f"llama-cpp-python did not resolve from {expected}; got {source or 'unknown index'}. ")


def validate_resolver_diagnostics(stderr: str) -> None:
    """Reject successful uv resolutions that silently omit unavailable extras."""
    missing = [line.strip() for line in stderr.splitlines() if MISSING_EXTRA.search(line)]
    if missing:
        raise MetadataError(
            "Python dependency resolution omitted requested extras: "
            + "; ".join(missing)
            + ". Publish a distribution version declaring these extras and update the local metadata if needed."
        )
    for line in stderr.splitlines():
        if line.strip().lower().startswith("warning:"):
            sinapsis_logger.warning("uv: {}", line.strip())
        elif line.strip():
            sinapsis_logger.debug("uv: {}", line.strip())


def lock_requirements(
    runner: Runner,
    requirements: tuple[str, ...],
    spec: ProviderSpec,
    python: str,
    target: Target,
    *,
    constraints: str = "",
    interpreter: str | None = None,
    editable: EditableProject | None = None,
    request: ProvisionRequest | None = None,
) -> str:
    """Resolve exact versions and distribution hashes without installing the environment."""
    if not requirements:
        return ""
    with tempfile.TemporaryDirectory(prefix="sinx-lock-") as work:
        source = Path(work) / "requirements.in"
        inputs = requirements
        if editable is not None:
            check_editable_source(editable)
            # The named requirement still constrains version and selects extras; the
            # editable URI forces uv to obtain metadata from this checkout.
            inputs = (*inputs, f"-e {editable_uri(editable)}")
        source.write_text("\n".join(inputs) + "\n", encoding="utf-8")
        command = [
            UV,
            "--no-config",
            "pip",
            "compile",
            str(source),
            "--no-header",
            # Dependency annotations contain random temporary input paths.
            "--no-annotate",
            "--emit-index-annotation",
            "--generate-hashes",
            "--emit-index-url",
            "--no-strip-extras",
            "--default-index",
            PYPI_INDEX,
            "--python-version",
            python,
            "--no-python-downloads",
        ]
        if interpreter:
            command.extend(("--python", interpreter))
        else:
            command.extend(("--python-platform", uv_platform(target)))
        if constraints:
            path = Path(work) / "constraints.txt"
            path.write_text(constraints, encoding="utf-8")
            command.extend(("--constraint", str(path)))
        llama_index = expected_llama_index(spec)
        command.extend(binary_policy(spec.uv_options))
        command.extend(spec.uv_options)
        entries = effective_indexes(request or ProvisionRequest())
        command.extend((*index_arguments(entries), "--index-strategy", REGISTRY.strategy))
        try:
            result = registry_command(runner, tuple(command), entries, timeout=RESOLVE_TIMEOUT)
        except CommandError as exc:
            raise incompatible(f"Python dependency resolution failed: {exc}") from exc
        validate_resolver_diagnostics(result.stderr)
        output = result.stdout.strip()
        if editable is not None:
            output = extract_editable_lock(output, editable)
            check_editable_source(editable)
    # Refuse a resolver output containing unpinned or unhashed packages.
    locked_versions(output)
    if llama_index:
        verify_llama_index(output, llama_index)
    for line in output.splitlines():
        if line.startswith(("--index-url ", "--extra-index-url ", "--index ", "--default-index ")):
            url = urlsplit(line.split(maxsplit=1)[1])
            if url.scheme != "https" or url.username or url.password or url.query or url.fragment:
                raise MetadataError("Lockfile contains an insecure or credential-bearing index URL.")
    return output.rstrip() + "\n" if output.strip() else ""


def extract_editable_lock(lock: str, project: EditableProject) -> str:
    """Keep the local source separate from the strictly hash-pinned external lock."""
    expected = f"-e {editable_uri(project)}"
    lines = lock.splitlines()
    if lines.count(expected) != 1:
        raise MetadataError(f"uv did not resolve the expected editable source: {project.path}")
    # An annotated lock may include comments below the editable line.
    external = "\n".join(line for line in lines if line != expected)
    if project.name in locked_versions(external):
        raise MetadataError(f"uv also resolved a published distribution for editable package {project.name}.")
    return external


def lock_entries(lock: str) -> tuple[Requirement, ...]:
    """Extract pinned requirements from uv's hash-annotated requirements format."""
    if lock.startswith("lock-version = "):
        return project_lock_entries(lock)
    entries: list[Requirement] = []
    for line in lock.replace("\\\n", " ").splitlines():
        text = line.strip()
        if not text or text.startswith(("#", "--")):
            continue
        package, _, hashes = text.partition(" --hash=")
        # Multiple indentation spaces before the hash are normal.
        try:
            requirement = Requirement(package.strip())
        except InvalidRequirement as exc:
            raise MetadataError(f"Invalid lock entry: {package}") from exc
        if (
            requirement.url
            or not re.match(r"sha256:[a-fA-F0-9]{64}(?:\s|$)", hashes)
            or len(tuple(requirement.specifier)) != 1
        ):
            raise MetadataError(f"Unpinned or unhashed lock entry: {package}")
        pin = next(iter(requirement.specifier))
        if pin.operator != "==" or "*" in pin.version:
            raise MetadataError(f"Unpinned lock entry: {package}")
        entries.append(requirement)
    return tuple(entries)


def locked_versions(lock: str) -> dict[str, str]:
    """Return canonical name-to-version mapping for an exact target lock."""
    versions: dict[str, str] = {}
    for entry in lock_entries(lock):
        key = canonicalize_name(entry.name)
        value = next(iter(entry.specifier)).version
        if key in versions and versions[key] != value:
            raise MetadataError(f"Multiple versions for {key} in a target-specific lock")
        versions[key] = value
    return versions


def constraint_text(lock: str) -> str:
    """Provide exact constraints for downstream application installation."""
    return "".join(f"{name}=={version}\n" for name, version in sorted(locked_versions(lock).items()))


def project_lock_entries(lock: str) -> tuple[Requirement, ...]:
    """Read uv's portable export for verification, not dependency resolution."""
    entries: list[Requirement] = []
    for package in tomllib.loads(lock).get("packages", []):
        if package.get("directory", {}).get("editable"):
            continue
        marker = f"; {package['marker']}" if "marker" in package else ""
        entries.append(Requirement(f"{package['name']}=={package['version']}{marker}"))
    return tuple(entries)

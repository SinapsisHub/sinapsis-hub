"""Resolve example declarations while preserving schema-1 compatibility."""

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from packaging.specifiers import InvalidSpecifier, SpecifierSet

from sinapsis_infra.core.errors import MetadataError
from sinapsis_infra.core.protocol import ProtocolExtra, protocol_extras
from sinapsis_infra.projects.metadata import parse_requirements, string_list, table
from sinapsis_infra.core.models import Acceleration, Backend, Capability
from sinapsis_infra.provisioning.resolution import parse_requirement

DEPENDENCIES = "dependencies"
SERVICES = "services"
VARIANTS = "variants"
DEFAULT_VARIANT = "default_variant"


@dataclass(frozen=True, slots=True)
class Service:
    """Logical native service; provider owns installation details."""

    name: str
    provider: str
    version: str
    acceleration: Acceleration = Acceleration.AUTO
    model: str | None = None
    alias: str | None = None
    endpoint_attribute: str | None = None
    endpoint_path: str = ""


@dataclass(frozen=True, slots=True)
class Entrypoint:
    """Reference to an existing application launcher, not a framework implementation."""

    type: str
    path: str | None = None
    command: tuple[str, ...] = ()
    port: int | None = None


@dataclass(frozen=True, slots=True)
class Example:
    """A resolved example variant, with legacy capability fields retained internally."""

    name: str
    variant: str | None
    packages: tuple[str, ...]
    dependencies: tuple[Capability, ...]
    acceleration: Acceleration
    config: str | None
    description: str
    default: bool = False
    services: tuple[Service, ...] = ()
    entrypoint: Entrypoint | None = None
    backends: tuple[Backend, ...] = (Backend.VENV, Backend.DOCKER)
    accelerators: tuple[str, ...] = ("any",)
    requires_python: str | None = None
    schema_version: int = 1
    assets: tuple[str, ...] = ()
    environment: tuple[str, ...] = ()
    protocol: tuple[ProtocolExtra, ...] | None = None


def read_document(path: Path) -> dict[str, object]:
    """Read a TOML file with a user-facing error."""
    try:
        with path.open("rb") as stream:
            return tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise MetadataError(f"Cannot read examples from {path}: {exc}") from exc


def fields(data: dict[str, object], allowed: set[str], context: str) -> None:
    """Reject misspelled or unsupported fields."""
    if unknown := data.keys() - allowed:
        raise MetadataError(f"Unknown {context} fields: {sorted(unknown)}")


def optional_string(data: dict[str, object], key: str) -> str | None:
    """Read an optional nonempty string."""
    value = data.get(key)
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise MetadataError(f"{key} must be a nonempty string")
    return cast(str | None, value)


def relative_path(value: str | None) -> str | None:
    """Reject absolute and escaping project paths on every OS."""
    if value is not None and (value.startswith("/") or "\\" in value or ":" in value or ".." in value.split("/")):
        raise MetadataError(f"Expected a project-relative path: {value}")
    return value


def accelerator(data: dict[str, object]) -> Acceleration:
    """Parse an acceleration requirement."""
    try:
        return Acceleration(str(data.get("acceleration", Acceleration.AUTO.value)))
    except ValueError as exc:
        raise MetadataError(f"Invalid acceleration: {exc}") from exc


def parse_services(infra: dict[str, object]) -> dict[str, Service]:
    """Validate declared logical service definitions."""
    result: dict[str, Service] = {}
    for name, raw in table(infra.get(SERVICES, {}), SERVICES).items():
        data = table(raw, name)
        fields(
            data, {"provider", "version", "acceleration", "model", "alias", "endpoint_attribute", "endpoint_path"}, name
        )
        provider, version = optional_string(data, "provider"), optional_string(data, "version")
        if not provider or not version:
            raise MetadataError(f"Service {name} requires provider and version")
        attribute = optional_string(data, "endpoint_attribute")
        if attribute and not re.fullmatch(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)+", attribute):
            raise MetadataError("Service endpoint_attribute must identify a full template attribute path")
        endpoint_path = optional_string(data, "endpoint_path") or ""
        if endpoint_path and (
            not endpoint_path.startswith("/")
            or endpoint_path.startswith("//")
            or "?" in endpoint_path
            or "#" in endpoint_path
            or ".." in endpoint_path.split("/")
        ):
            raise MetadataError("Service endpoint_path must be an absolute HTTP path")
        result[name] = Service(
            name,
            provider,
            version,
            accelerator(data),
            optional_string(data, "model"),
            optional_string(data, "alias"),
            attribute,
            endpoint_path,
        )
    return result


def parse_entrypoint(raw: object) -> Entrypoint | None:
    """Parse the primary runtime entrypoint without launching it."""
    if raw is None:
        return None
    data = table(raw, "entrypoint")
    fields(data, {"type", "path", "command", "port"}, "entrypoint")
    kind = optional_string(data, "type")
    path = relative_path(optional_string(data, "path"))
    # Command arguments are ordered and can legitimately repeat.
    command = data.get("command", [])
    if not isinstance(command, list) or not all(isinstance(arg, str) for arg in command):
        raise MetadataError("entrypoint.command must be an argv list")
    port = data.get("port")
    if port is not None and (type(port) is not int or not 1 <= port <= 65535):
        raise MetadataError("entrypoint.port must be between 1 and 65535")
    if kind not in ("agent", "streamlit", "gradio", "command"):
        raise MetadataError(f"Unknown entrypoint type: {kind}")
    if kind in ("streamlit", "gradio") and not path:
        raise MetadataError(f"{kind} entrypoint requires path")
    if kind == "command" and not command:
        raise MetadataError("Command entrypoint requires argv")
    return Entrypoint(kind, path, tuple(cast(list[str], command)), cast(int | None, port))


def combined(common: dict[str, object], extra: dict[str, object], key: str) -> tuple[str, ...]:
    """Merge additive declaration fields without changing their order."""
    return tuple(dict.fromkeys((*string_list(common.get(key, []), key), *string_list(extra.get(key, []), key))))


def merge_example(
    name: str,
    variant: str | None,
    common: dict[str, object],
    extra: dict[str, object],
    *,
    schema: int = 1,
    infra: dict[str, object] | None = None,
    requires_python: str | None = None,
) -> Example:
    """Resolve common and variant declarations; v2 dependencies are package requirements."""
    infra = infra or {}
    merged = common | extra
    config = relative_path(optional_string(merged, "config"))
    description = optional_string(merged, "description") or ""
    requirements = parse_requirements(infra)
    default = variant is None or common.get(DEFAULT_VARIANT) == variant
    # Unlike assets and dependencies, protocol is a complete selection; a variant can replace it.
    protocol = protocol_extras(string_list(common["protocol"], "protocol")) if "protocol" in common else None
    if "protocol" in extra:
        protocol = protocol_extras(string_list(extra["protocol"], "protocol"))
    if schema == 1:
        packages = combined(common, extra, "packages")
        try:
            deps = tuple(Capability(dep) for dep in combined(common, extra, DEPENDENCIES))
        except ValueError as exc:
            raise MetadataError(f"Invalid legacy capability in {name}: {exc}") from exc
        return Example(
            name, variant, packages, deps, accelerator(merged), config, description, default=default, protocol=protocol
        )
    allowed = {
        DEPENDENCIES,
        SERVICES,
        "acceleration",
        "config",
        "description",
        "entrypoint",
        "assets",
        "environment",
        "protocol",
    }
    assets = combined(common, extra, "assets")
    for asset in assets:
        if not asset or any(part in ("", ".", "..") for part in asset.split("/")):
            raise MetadataError(f"Invalid asset path: {asset}")
        relative_path(asset)
    fields(common, allowed | {VARIANTS, DEFAULT_VARIANT}, name)
    fields(extra, allowed, f"{name}.{variant}")
    packages = tuple(str(parse_requirement(item)) for item in combined(common, extra, DEPENDENCIES))
    services = parse_services(infra)
    references = combined(common, extra, SERVICES)
    if missing := set(references) - services.keys():
        raise MetadataError(f"Unknown services in {name}: {sorted(missing)}")
    return Example(
        name,
        variant,
        packages,
        (),
        accelerator(merged),
        config,
        description,
        default,
        tuple(services[ref] for ref in references),
        parse_entrypoint(merged.get("entrypoint")),
        requirements.backends,
        requirements.accelerators,
        requires_python,
        schema,
        assets,
        combined(common, extra, "environment"),
        protocol,
    )


def load_examples(path: Path) -> tuple[Example, ...]:
    """Load validated example variants from a project, without importing packages."""
    document = read_document(path)
    sinapsis = table(table(document.get("tool", {}), "tool").get("sinapsis", {}), "tool.sinapsis")
    examples = table(sinapsis.get("examples", {}), "tool.sinapsis.examples")
    if not examples:
        return ()
    infra = table(sinapsis.get("infra", {}), "tool.sinapsis.infra")
    schema = infra.get("schema_version", 1)
    if type(schema) is not int or schema not in (1, 2):
        raise MetadataError(f"Unsupported infrastructure schema: {schema}")
    requires_python = None
    if schema == 2:
        fields(infra, {"schema_version", "enabled", "backends", "accelerators", SERVICES, "extras"}, "infra")
        if infra.get("enabled") is not True:
            raise MetadataError(f"Infrastructure is not enabled in {path}")
        requires_python = optional_string(table(document.get("project", {}), "project"), "requires-python")
        if requires_python:
            try:
                SpecifierSet(requires_python)
            except InvalidSpecifier as exc:
                raise MetadataError(f"Invalid requires-python: {requires_python}") from exc
        parse_services(infra)
        for key, value in table(infra.get("extras", {}), "infra.extras").items():
            fields(table(value, key), {"accelerators", "backends"}, key)
    results: list[Example] = []
    for name, entry in sorted(examples.items()):
        common = table(entry, name)
        variants = table(common.get(VARIANTS, {}), f"{name}.variants")
        default = optional_string(common, DEFAULT_VARIANT)
        if default is not None and default not in variants:
            raise MetadataError(f"Unknown default variant {default!r} for {name}")
        choices = variants.items() if variants else ((None, {}),)
        for variant, value in choices:
            results.append(
                merge_example(
                    name,
                    variant,
                    common,
                    table(value, str(variant)),
                    schema=schema,
                    infra=infra,
                    requires_python=requires_python,
                )
            )
    return tuple(results)


def select_variant(examples: tuple[Example, ...], name: str, variant: str | None) -> Example:
    """Select an explicit variant, the declared default, or the only variant."""
    matches = [item for item in examples if item.name == name]
    if variant is not None:
        matches = [item for item in matches if item.variant == variant]
    elif len(matches) > 1:
        defaults = [item for item in matches if item.default]
        if defaults:
            matches = defaults
    if len(matches) != 1:
        available = [item.variant for item in examples if item.name == name]
        raise MetadataError(f"Example {name!r} is missing or ambiguous. Available variants: {available}")
    return matches[0]


def select_example(path: Path, name: str, variant: str | None) -> Example:
    """Read a project and select an example variant."""
    return select_variant(load_examples(path), name, variant)

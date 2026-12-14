"""Ordered uv registries and short-lived authentication at the execution boundary."""

import asyncio
import base64
import os
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from urllib.parse import quote, urlsplit, urlunsplit

from sinapsis.logging import sinapsis_logger

from sinapsis_infra.core.commands import CommandResult, Runner
from sinapsis_infra.core.constants import PYPI_INDEX
from sinapsis_infra.core.errors import CommandError, MetadataError, RegistryAuthenticationError
from sinapsis_infra.core.models import ProvisionPlan, ProvisionRequest
from sinapsis_infra.env_vars import REGISTRY_DEFAULTS, REGISTRY_ENV


class RegistryAccess(StrEnum):
    """Authentication policy for a built-in registry."""

    PUBLIC = "public"
    OPTIONAL = "optional"
    RESTRICTED = "restricted"


@dataclass(frozen=True, slots=True)
class Registry:
    """Credential-free index identity."""

    name: str
    url: str
    access: RegistryAccess = RegistryAccess.PUBLIC

    def document(self) -> dict[str, str]:
        """Return uv project configuration without secrets."""
        return {"name": self.name, "url": self.url}


@dataclass(frozen=True, slots=True)
class RegistryConstants:
    """Protocol values and canonical registry names."""

    token_username: str = "__token__"
    cloud_profile: str = "cloud"
    dependencies: str = "sinapsis-dependencies"
    pypi: str = "pypi"
    community: str = "sinapsis-community"
    internal: str = "sinapsis-internal"
    private: str = "sinapsis-private"
    strategy: str = "first-index"
    cloud_help: str = "Run sinx-cloud configure to authenticate with an account that has registry access."


REGISTRY = RegistryConstants()
# Index ordering is managed in one place; ambient flags must not silently
# override it. Named credentials, netrc and standard uv authentication remain usable.
INDEX_ENV = ("UV_INDEX", "UV_DEFAULT_INDEX", "UV_INDEX_URL", "UV_EXTRA_INDEX_URL", "UV_INDEX_STRATEGY")
_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]*")
_AUTH_ERROR = re.compile(r"\b(?:401\s+Unauthorized|403\s+Forbidden|authentication required)\b", re.IGNORECASE)
_ERROR_URL = re.compile(r"""https://[^\s<>"'()]+""")
_PUBLIC_NAMES = frozenset((REGISTRY.dependencies, REGISTRY.pypi))
_PUBLIC_HOSTS = frozenset((urlsplit(REGISTRY_DEFAULTS.dependencies).hostname, urlsplit(PYPI_INDEX).hostname))
_CLOUD_HOSTS = {
    REGISTRY.community: urlsplit(REGISTRY_DEFAULTS.community).hostname,
    REGISTRY.internal: urlsplit(REGISTRY_DEFAULTS.internal).hostname,
    REGISTRY.private: urlsplit(REGISTRY_DEFAULTS.private).hostname,
}


def index_url(value: str) -> str:
    """Accept only credential-free HTTPS Simple API endpoints."""
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError:
        raise MetadataError("Invalid package registry URL") from None
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or any(char.isspace() or ord(char) < 32 for char in value)
        or "\\" in value
    ):
        raise MetadataError("Package registry URLs must use HTTPS without embedded credentials, query or fragment")
    host = parsed.hostname.lower()
    authority = f"[{host}]" if ":" in host else host
    if port is not None and port != 443:
        authority += f":{port}"
    return urlunsplit(("https", authority, parsed.path.rstrip("/") + "/", "", ""))


def builtins() -> tuple[Registry, ...]:
    """Read central registry configuration in the intended priority order."""
    return (
        Registry(REGISTRY.dependencies, index_url(REGISTRY_ENV.dependencies.value)),
        Registry(REGISTRY.pypi, index_url(PYPI_INDEX)),
        Registry(REGISTRY.community, index_url(REGISTRY_ENV.community.value), RegistryAccess.OPTIONAL),
        Registry(REGISTRY.internal, index_url(REGISTRY_ENV.internal.value), RegistryAccess.RESTRICTED),
        Registry(REGISTRY.private, index_url(REGISTRY_ENV.private.value), RegistryAccess.RESTRICTED),
    )


def registry_options(request: ProvisionRequest) -> tuple[str, ...]:
    """Generate named CLI indexes for non-project uv resolution."""
    entries = effective_indexes(request)
    return index_arguments(entries)


def index_arguments(entries: Sequence[Mapping[str, object]]) -> tuple[str, ...]:
    """Translate ordered, non-explicit index entries to uv CLI options."""
    arguments: list[str] = []
    for entry in entries:
        if entry.get("explicit"):
            continue
        arguments.extend(("--index", f"{entry['name']}={entry['url']}"))
    return tuple(arguments)


def effective_indexes(request: ProvisionRequest, configuration: dict | None = None) -> list[dict]:
    """Combine central registries, project declarations and CLI extras without duplicates.

    Existing root source bindings are preserved by rewriting aliases to the
    canonical registry name where their URL is identical. An explicit binding
    to a restricted built-in registry is an opt-in to that registry.
    """
    configuration = configuration if configuration is not None else {}
    configured = configuration.get("index", [])
    if not isinstance(configured, list):
        raise MetadataError("Invalid uv index configuration")
    sources = configuration.get("sources", {})
    bindings = [item for value in sources.values() for item in (value if isinstance(value, list) else [value])]
    bound = {item.get("index") for item in bindings}
    central = builtins()
    by_url = {entry.url: entry for entry in central}
    if len(by_url) != len(central):
        raise MetadataError("Managed registry URLs must be distinct")
    defaults = {
        REGISTRY.dependencies: REGISTRY_DEFAULTS.dependencies,
        REGISTRY.community: REGISTRY_DEFAULTS.community,
        REGISTRY.internal: REGISTRY_DEFAULTS.internal,
        REGISTRY.private: REGISTRY_DEFAULTS.private,
    }
    for registry in central:
        if registry.name in defaults:
            by_url.setdefault(index_url(defaults[registry.name]), registry)
    # Older projects use the registry root instead of its Simple API path.
    dependencies = central[0]
    dependency_urls = [value for value, registry in by_url.items() if registry == dependencies]
    for value in dependency_urls:
        parsed = urlsplit(value)
        legacy_root = index_url(urlunsplit((parsed.scheme, parsed.netloc, "/", "", "")))
        by_url.setdefault(legacy_root, dependencies)
    aliases: dict[str, str] = {}
    explicit_restricted: set[str] = set()
    custom: list[dict] = []
    reserved = {item.name for item in central}
    for raw in configured:
        if not isinstance(raw, dict) or not isinstance(raw.get("url"), str):
            raise MetadataError("Invalid uv index declaration")
        entry = dict(raw)
        url = index_url(entry["url"])
        name = entry.get("name")
        if name is not None and (not isinstance(name, str) or not _NAME.fullmatch(name)):
            raise MetadataError("Invalid uv index name")
        if registry := by_url.get(url):
            if name:
                aliases[name] = registry.name
                if name in bound and registry.access == RegistryAccess.RESTRICTED:
                    explicit_restricted.add(registry.name)
            continue
        if name in reserved:
            raise MetadataError("Project index name conflicts with a managed Sinapsis registry")
        entry["url"] = url
        entry.pop("default", None)
        custom.append(entry)
    for item in bindings:
        if item.get("index") in aliases:
            item["index"] = aliases[item["index"]]
    result = [
        entry.document()
        for entry in central
        if entry.access != RegistryAccess.RESTRICTED or request.internal_indexes or entry.name in explicit_restricted
    ]
    urls = {entry["url"] for entry in result}
    names = {entry["name"] for entry in result}
    unnamed = (
        {"url": index_url(url), "name": f"user-{position}"} for position, url in enumerate(request.extra_index_urls, 1)
    )
    for position, entry in enumerate((*custom, *unnamed), 1):
        url = entry["url"]
        if url in urls:
            # Multiple aliases for a project source should not be discarded silently.
            if entry.get("name") and entry["name"] not in names and entry["name"] in bound:
                raise MetadataError("Multiple named uv indexes refer to the same bound registry")
            continue
        if url in by_url and by_url[url].access == RegistryAccess.RESTRICTED:
            raise MetadataError("Use --internal to enable restricted Sinapsis registries")
        name = entry.get("name", f"project-{position}")
        if name in names or name in reserved:
            raise MetadataError("Duplicate or reserved uv index name")
        result.append({**entry, "name": name})
        urls.add(url)
        names.add(name)
    auth_names = credential_names(result)
    if len(set(auth_names)) != len(auth_names):
        raise MetadataError("Index names collide after uv credential-name normalization")
    configuration["index"] = result
    configuration["index-strategy"] = REGISTRY.strategy
    return result


def plan_indexes(plan: ProvisionPlan) -> list[dict]:
    """Select configured indexes that actually supply locked distributions."""
    if plan.project_manifest is not None:
        entries = tomllib.loads(plan.project_manifest).get("tool", {}).get("uv", {}).get("index", [])
        packages = tomllib.loads(plan.project_lock or "").get("package", [])
        origins = {index_url(item["source"]["registry"]) for item in packages if "registry" in item.get("source", {})}
        return [entry for entry in entries if index_url(entry["url"]) in origins]
    entries = []
    for value in plan.index_options[1::2]:
        name, _, url = value.partition("=")
        entries.append({"name": name, "url": url})
    # New pip locks record provenance. Older locks have no annotations, so
    # allow their configured indexes to be queried, still without eager auth.
    origins = {
        index_url(line.strip().removeprefix("# from "))
        for line in plan.lock.splitlines()
        if line.strip().startswith("# from https://")
    }
    return [entry for entry in entries if not origins or index_url(entry["url"]) in origins]


def credential_indexes(entries: Sequence[Mapping[str, object]]) -> tuple[Mapping[str, object], ...]:
    """Public built-in registries must never receive credentials from infra."""
    return tuple(
        entry
        for entry in entries
        if entry["name"] not in _PUBLIC_NAMES and urlsplit(str(entry["url"])).hostname not in _PUBLIC_HOSTS
    )


def cloud_index(entry: Mapping[str, object]) -> bool:
    """Only the corresponding trusted Sinapsis host may receive cloud credentials."""
    url = urlsplit(str(entry["url"]))
    name = str(entry["name"])
    return (
        name in _CLOUD_HOSTS
        and url.scheme == "https"
        and url.hostname == _CLOUD_HOSTS[name]
        and url.port in (None, 443)
    )


def auth_challenge(detail: str, entries: Sequence[Mapping[str, object]]) -> Mapping[str, object] | None:
    """Identify a restricted Sinapsis registry from an actual uv HTTP auth error.

    Fail closed if the challenge cannot be attributed to precisely one trusted
    registry. Never treat a 401 on official PyPI or the patched registry as a
    request for cloud credentials. Both uv and BuildKit wrap URLs across lines.
    """
    lines = detail.splitlines()
    targets: set[tuple[str, int | None]] = set()
    for index, line in enumerate(lines):
        if not _AUTH_ERROR.search(line):
            continue
        urls = _ERROR_URL.findall(line)
        if not urls:
            for offset in (1, -1, 2, -2):
                neighbor = index + offset
                if 0 <= neighbor < len(lines):
                    urls = _ERROR_URL.findall(lines[neighbor])
                    if urls:
                        break
        if not urls:
            # Other copies of the same error may contain its URL.
            continue
        for value in urls:
            try:
                parsed = urlsplit(value.rstrip(".,:;]"))
                if parsed.hostname:
                    targets.add((parsed.hostname, parsed.port or 443))
            except ValueError:
                return None
    if len(targets) != 1:
        return None
    for entry in entries:
        if cloud_index(entry):
            parsed = urlsplit(str(entry["url"]))
            if (parsed.hostname, parsed.port or 443) in targets:
                return entry
    return None


def credential_names(entries: Sequence[Mapping[str, object]]) -> tuple[str, ...]:
    """Return uv environment variable names, not their values."""
    result: list[str] = []
    for entry in entries:
        name = re.sub(r"[^A-Z0-9]", "_", str(entry["name"]).upper())
        result.extend((f"UV_INDEX_{name}_USERNAME", f"UV_INDEX_{name}_PASSWORD"))
    return tuple(result)


async def cloud_token() -> str | None:
    """Retrieve the existing default cloud credential, including SDK refresh."""
    from keyring.errors import KeyringError
    from sinapsis_sdk.cloud_api._auth import AuthManager
    from sinapsis_sdk.cloud_api._config import ConfigStore
    from sinapsis_sdk.cloud_api._credentials import create_credential_store
    from sinapsis_sdk.common.exceptions import AuthenticationError

    auth = None
    try:
        store = ConfigStore()
        config = store.load()
        # sinx-cloud configures the canonical cloud profile's endpoint. Reuse
        # that endpoint for token refresh without adding profile-scoped storage.
        profiles = store.load_raw().get("profiles", {})
        if isinstance(profiles, dict):
            profile = profiles.get(REGISTRY.cloud_profile, {})
            if isinstance(profile, dict) and isinstance(profile.get("api_url"), str):
                config = replace(config, api_url=profile["api_url"])
        auth = AuthManager(config, create_credential_store())
        return await auth.get_access_token() if auth.is_configured() else None
    except (AuthenticationError, KeyringError, OSError, ValueError):
        # Do not expose credential-bearing exception details.
        sinapsis_logger.debug("Default cloud credentials are unavailable for package registry authentication")
        return None
    finally:
        if auth is not None:
            await auth.aclose()


def registry_credentials(entries: Sequence[Mapping[str, object]]) -> dict[str, str]:
    """Read explicit uv credentials only; never access the cloud keyring here."""
    names = credential_names(credential_indexes(entries))
    return {name: os.environ[name] for name in names if name in os.environ}


def required_cloud_token() -> str:
    """Read the existing cloud credential only after a restricted auth challenge."""
    try:
        token = asyncio.run(cloud_token())
    except ImportError as exc:
        name = (
            exc.name
            if isinstance(exc.name, str) and re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_.]*", exc.name)
            else "SDK authentication"
        )
        raise RegistryAuthenticationError(
            f"Cloud authentication dependency unavailable: {name}. Reinstall sinapsis-infra with its dependencies."
        ) from None
    if not token:
        raise RegistryAuthenticationError(REGISTRY.cloud_help)
    return token


def registry_environment(credentials: Mapping[str, str]) -> dict[str, str | None]:
    """Isolate index order and named credentials for this uv or BuildKit process."""
    inherited = (
        name for name in os.environ if name.startswith("UV_INDEX_") and name.endswith(("_USERNAME", "_PASSWORD"))
    )
    return {**dict.fromkeys((*INDEX_ENV, *inherited)), **credentials}


def redact(value: str, credentials: Mapping[str, str]) -> str:
    """Remove raw, URL-encoded and Basic-auth forms of supplied credentials."""
    secrets = {secret for key, secret in credentials.items() if key.endswith("_PASSWORD") and secret}
    for name, username in credentials.items():
        if name.endswith("_USERNAME") and (password := credentials.get(name.removesuffix("_USERNAME") + "_PASSWORD")):
            secrets.add(base64.b64encode(f"{username}:{password}".encode()).decode())
    for secret in sorted(secrets, key=len, reverse=True):
        value = value.replace(secret, "[redacted]").replace(quote(secret, safe=""), "[redacted]")
    return value


def registry_command(
    runner: Runner,
    args: tuple[str, ...],
    entries: Sequence[Mapping[str, object]],
    *,
    timeout: int,
    live: bool = False,
    environment: Mapping[str, str | None] | None = None,
    buildkit: bool = False,
) -> CommandResult:
    """Resolve/install anonymously first, authenticating only challenged restricted registries.

    Each affected registry may be retried once. Only process-local credential
    values reach uv or BuildKit; they never enter the command or plan identity.
    """
    auth = registry_credentials(entries)
    token: str | None = None
    attempted: set[str] = set()
    can_retry = any(cloud_index(entry) for entry in entries)
    capture = bool(auth or can_retry)
    if live and capture:
        sinapsis_logger.info("Running {} operation", args[0])
    while True:
        command = args
        if buildkit:
            secrets = tuple(part for name in sorted(auth) for part in ("--secret", f"id={name},env={name}"))
            command = (*args[:-1], *secrets, args[-1])
        overrides = {**registry_environment(auth), **(environment or {})}
        try:
            result = runner.run(command, timeout=timeout, live=live and not capture, environment=overrides)
        except CommandError as exc:
            raise CommandError(redact(str(exc), auth)) from None
        result = CommandResult(result.returncode, redact(result.stdout, auth), redact(result.stderr, auth))
        if result.returncode == 0:
            if live and capture:
                sinapsis_logger.info("{} operation completed", args[0])
            return result
        detail = result.stderr.strip() or result.stdout.strip()
        challenge = auth_challenge(detail, entries)
        if challenge is not None:
            name = str(challenge["name"])
            username, password = credential_names((challenge,))
            if name not in attempted and not (auth.get(username) and auth.get(password)):
                attempted.add(name)
                sinapsis_logger.info("Restricted package registry {} requires authentication", name)
                token = token or required_cloud_token()
                auth.update({username: REGISTRY.token_username, password: token})
                capture = True
                continue
            raise RegistryAuthenticationError(f"{detail[-3000:]} {REGISTRY.cloud_help}")
        if _AUTH_ERROR.search(detail):
            raise RegistryAuthenticationError(
                f"{detail[-3000:]} Registry rejected the request; no cloud credential retry for this registry."
            )
        raise CommandError(f"{args[0]} exited {result.returncode}: {detail[-3000:] or 'See command output above.'}")

"""Explicit server configuration; HTTP serving never inherits local credentials."""

import re
from dataclasses import dataclass
from ipaddress import ip_address
from pathlib import Path
from typing import Literal, Self
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator


@dataclass(frozen=True, slots=True)
class Defaults:
    """Shared limits and upstream defaults."""

    api_url: str = "https://api.sinapsis.tech"
    release: str = "latest"
    timeout: float = 30.0
    local_timeout: float = 120.0
    max_response_bytes: int = 1_000_000
    max_page_size: int = 50
    host: str = "127.0.0.1"
    port: int = 8000
    path: str = "/mcp"
    concurrency: int = 100
    shutdown_timeout: int = 30
    health_path: str = "/healthz"
    readiness_path: str = "/readyz"


DEFAULTS = Defaults()


def exact_authority(value: str) -> str:
    """Validate a literal hostname or IP address with an optional port.

    Args:
        value: HTTP Host value, not a URL or wildcard pattern.

    Returns:
        The canonical authority.

    Raises:
        ValueError: If the authority is ambiguous or invalid.
    """
    if not value or any(character.isspace() or character in "*/\\?#@%" for character in value):
        raise ValueError("Expected an exact host without wildcard, path or credentials.")
    parsed = urlsplit(f"//{value}")
    hostname = parsed.hostname
    if hostname is None or parsed.port == 0:
        raise ValueError("Expected a valid host and optional nonzero port.")
    try:
        ip_address(hostname)
    except ValueError:
        if not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*", hostname):
            raise ValueError("Expected a valid ASCII hostname or IP address.") from None
    authority = f"[{hostname}]" if ":" in hostname else hostname
    if parsed.port is not None:
        authority += f":{parsed.port}"
    if value != authority:
        raise ValueError("Expected a canonical lowercase host and optional port.")
    return authority


def exact_origin(value: str) -> str:
    """Validate an exact HTTPS origin or a loopback HTTP origin."""
    parsed = urlsplit(value)
    authority = exact_authority(parsed.netloc)
    if value != f"{parsed.scheme}://{authority}":
        raise ValueError("Expected an origin containing only scheme and authority.")
    if parsed.scheme == "https":
        return value
    if parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}:
        return value
    raise ValueError("Browser origins must use HTTPS except on loopback.")


def split_allowlist(value: str | None) -> tuple[str, ...]:
    """Parse comma-separated exact hosts or origins."""
    return tuple(item.strip() for item in (value or "").split(",") if item.strip())


class Settings(BaseModel):
    """Select tools and network settings permitted for a server process."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    transport: Literal["stdio", "streamable-http"] = "stdio"
    cloud: bool = False
    local_api: bool = False
    local: bool = False
    execution: bool = False
    project_dir: Path = Field(default_factory=Path.cwd)
    local_timeout: float = Field(default=DEFAULTS.local_timeout, gt=0, le=3600)
    host: str = DEFAULTS.host
    port: int = Field(default=DEFAULTS.port, ge=1, le=65535)
    path: str = DEFAULTS.path
    allowed_hosts: tuple[str, ...] = ()
    allowed_origins: tuple[str, ...] = ()
    concurrency: int = Field(default=DEFAULTS.concurrency, ge=1, le=10000)
    shutdown_timeout: int = Field(default=DEFAULTS.shutdown_timeout, ge=1, le=300)

    @model_validator(mode="after")
    def check_permissions(self) -> Self:
        """Reject privilege combinations not supported by the transport."""
        if self.transport == "streamable-http" and (self.cloud or self.local or self.local_api or self.execution):
            raise ValueError("HTTP mode is anonymous discovery only; use stdio for privileged operations.")
        if self.execution and not (self.cloud or self.local or self.local_api):
            raise ValueError("Execution requires --local, --local-api or --cloud.")
        if not self.project_dir.is_dir():
            raise ValueError("The project directory must exist.")
        return self

    @model_validator(mode="after")
    def check_network(self) -> Self:
        """Validate network settings before starting an HTTP listener."""
        address = ip_address(self.host)
        if not address.is_loopback and not self.allowed_hosts:
            raise ValueError("Non-loopback binding requires an explicit allowed-host list.")
        if not re.fullmatch(r"(?:/[A-Za-z0-9_-]+)+", self.path):
            raise ValueError("Use an exact MCP path without a trailing slash.")
        if self.path in {DEFAULTS.health_path, DEFAULTS.readiness_path}:
            raise ValueError("The MCP path cannot overlap a health endpoint.")
        for host in self.allowed_hosts:
            exact_authority(host)
        for origin in self.allowed_origins:
            exact_origin(origin)
        return self

    @property
    def effective_allowed_hosts(self) -> list[str]:
        """Return explicit hosts or loopback defaults for the configured port."""
        if self.allowed_hosts:
            return list(self.allowed_hosts)
        # Include the actual loopback bind address, including IPv6 literals.
        bind_host = f"[{self.host}]" if ":" in self.host else self.host
        hosts = dict.fromkeys(("localhost", "127.0.0.1", "[::1]", bind_host))
        return [value for host in hosts for value in (host, f"{host}:{self.port}")]

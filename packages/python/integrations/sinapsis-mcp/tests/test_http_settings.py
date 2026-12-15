"""Validate self-hosting configuration independently of optional dependencies."""

import pytest
from pydantic import ValidationError

from sinapsis_mcp.settings import Settings, split_allowlist


def test_loopback_defaults() -> None:
    """Allow only exact loopback hosts and the selected port by default."""
    settings = Settings(transport="streamable-http", port=9001)
    assert settings.host == "127.0.0.1"
    assert settings.path == "/mcp"
    assert settings.effective_allowed_hosts == [
        "localhost",
        "localhost:9001",
        "127.0.0.1",
        "127.0.0.1:9001",
        "[::1]",
        "[::1]:9001",
    ]
    assert settings.allowed_origins == ()


def test_explicit_network() -> None:
    """Keep external authorities independent of the internal listener."""
    settings = Settings(
        transport="streamable-http",
        host="0.0.0.0",
        port=8000,
        path="/custom/mcp",
        allowed_hosts=("mcp.example.test", "mcp.example.test:443"),
        allowed_origins=("https://client.example.test",),
    )
    assert settings.effective_allowed_hosts == ["mcp.example.test", "mcp.example.test:443"]
    assert settings.path == "/custom/mcp"


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.10", "example.test"])
def test_bind_requires_explicit_hosts(host: str) -> None:
    """Non-loopback listeners cannot start without an explicit host policy."""
    with pytest.raises(ValidationError):
        Settings(transport="streamable-http", host=host)


@pytest.mark.parametrize(
    "host",
    [
        "*",
        "*.example.test",
        "localhost:*",
        "https://example.test",
        "a@b",
        "a/b",
        "a:0",
        "a:",
        "a:65536",
        "a%2ecom",
        "EXAMPLE.test",
    ],
)
def test_invalid_host(host: str) -> None:
    """Reject wildcard, malformed and ambiguous Host values."""
    with pytest.raises(ValidationError):
        Settings(allowed_hosts=(host,))


@pytest.mark.parametrize(
    "origin",
    [
        "*",
        "null",
        "http://example.test",
        "https://example.test/",
        "https://example.test/path",
        "https://example.test?",
        "https://user@example.test",
    ],
)
def test_invalid_origin(origin: str) -> None:
    """Require exact TLS origins except on loopback."""
    with pytest.raises(ValidationError):
        Settings(allowed_origins=(origin,))


@pytest.mark.parametrize("path", ["/", "mcp", "/mcp/", "/mcp//foo", "/mcp/../api", "/mcp/%2e", "/healthz", "/readyz"])
def test_invalid_path(path: str) -> None:
    """Disallow ambiguous or reserved endpoint paths."""
    with pytest.raises(ValidationError):
        Settings(path=path)


def test_allowlist_parsing() -> None:
    """Parse explicit comma-separated lists without wildcard defaults."""
    assert split_allowlist("localhost:8000, [::1]:8000, ") == ("localhost:8000", "[::1]:8000")
    assert split_allowlist(None) == ()


def test_ipv6_and_local_origin() -> None:
    """Support literal IPv6 loopback and explicit local browser access."""
    settings = Settings(host="::1", allowed_hosts=("[::1]:8000",), allowed_origins=("http://[::1]:3000",))
    assert settings.effective_allowed_hosts == ["[::1]:8000"]

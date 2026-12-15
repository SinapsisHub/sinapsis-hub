"""Exercise real SDK transport controls and shared environment configuration."""

from importlib.util import find_spec

import pytest
from pydantic import ValidationError

from sinapsis_mcp.settings import DEFAULTS, Settings

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        any(find_spec(module) is None for module in ("mcp", "sinapsis", "starlette", "uvicorn")),
        reason="HTTP extra unavailable",
    ),
]


def test_environment_and_cli_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use actual EnvVarEntry values and let explicit options override them."""
    monkeypatch.setenv("SINAPSIS_MCP_HOST", "0.0.0.0")
    monkeypatch.setenv("SINAPSIS_MCP_PORT", "9000")
    monkeypatch.setenv("SINAPSIS_MCP_PATH", "/custom/mcp")
    monkeypatch.setenv("SINAPSIS_MCP_ALLOWED_HOSTS", "mcp.example.test, mcp.example.test:443")
    monkeypatch.setenv("SINAPSIS_MCP_ALLOWED_ORIGINS", "https://client.example.test")
    from sinapsis_mcp.env_vars import load_http_settings

    settings = load_http_settings({"transport": "streamable-http", "port": 9001})
    assert settings.host == "0.0.0.0"
    assert settings.port == 9001
    assert settings.path == "/custom/mcp"
    assert settings.allowed_hosts == ("mcp.example.test", "mcp.example.test:443")
    assert settings.allowed_origins == ("https://client.example.test",)
    with pytest.raises(ValidationError):
        load_http_settings({"transport": "streamable-http", "cloud": True})


def test_health_and_custom_route() -> None:
    """Return finite process probes and serve only the chosen MCP path."""
    from starlette.testclient import TestClient

    from sinapsis_mcp.http import create_http_app

    settings = Settings(transport="streamable-http", path="/custom/mcp")
    with TestClient(create_http_app(settings), base_url="http://127.0.0.1:8000") as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/readyz").json() == {"status": "ready"}
        assert client.get("/mcp", follow_redirects=False).status_code == 404
        assert client.get("/.well-known/oauth-protected-resource/mcp").status_code == 404


def test_transport_security() -> None:
    """Enforce exact Host and Origin checks and the request-body size limit."""
    from starlette.testclient import TestClient

    from sinapsis_mcp.http import create_http_app

    settings = Settings(transport="streamable-http", allowed_hosts=("mcp.example.test",))
    headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
    payload = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    with TestClient(create_http_app(settings), base_url="https://mcp.example.test") as client:
        response = client.post("/mcp", headers={**headers, "Host": "evil.example.test"}, json=payload)
        assert response.status_code == 421
        response = client.post("/mcp", headers={**headers, "Origin": "https://evil.example.test"}, json=payload)
        assert response.status_code == 403
        response = client.post("/mcp", headers=headers, content=b"x" * (DEFAULTS.max_response_bytes + 1))
        assert response.status_code == 413


def test_browser_preflight() -> None:
    """Allow configured browser origins without credentialed CORS."""
    from starlette.testclient import TestClient

    from sinapsis_mcp.http import create_http_app

    origin = "https://client.example.test"
    settings = Settings(transport="streamable-http", allowed_origins=(origin,))
    with TestClient(create_http_app(settings), base_url="http://127.0.0.1:8000") as client:
        headers = {
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type,MCP-Protocol-Version,Mcp-Method,Mcp-Name",
        }
        response = client.options("/mcp", headers=headers)
        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == origin
        assert "access-control-allow-credentials" not in response.headers
        response = client.options("/mcp", headers={**headers, "Origin": "https://evil.example.test"})
        assert response.status_code == 400

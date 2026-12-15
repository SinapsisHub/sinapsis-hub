"""Optional stateless HTTP transport for the same anonymous MCP server."""

import uvicorn
from mcp.server.transport_security import TransportSecuritySettings
from sinapsis.logging import sinapsis_logger
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from sinapsis_mcp.settings import DEFAULTS, Settings


def health(_request: Request) -> JSONResponse:
    """Report process health without revealing configuration or account data."""
    return JSONResponse({"status": "ok"}, headers={"Cache-Control": "no-store"})


def readiness(_request: Request) -> JSONResponse:
    """Report ASGI startup readiness, not upstream API availability."""
    return JSONResponse({"status": "ready"}, headers={"Cache-Control": "no-store"})


def create_http_app(settings: Settings) -> Starlette:
    """Attach transport security and finite probes to the existing server.

    Args:
        settings: Validated HTTP configuration.

    Returns:
        Stateless ASGI application.
    """
    if settings.transport != "streamable-http":
        raise ValueError("HTTP application requires Streamable HTTP settings.")
    from sinapsis_mcp.server import create_server

    server = create_server(settings)
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=settings.effective_allowed_hosts,
        allowed_origins=list(settings.allowed_origins),
    )
    app = server.streamable_http_app(
        streamable_http_path=settings.path,
        stateless_http=True,
        json_response=True,
        max_request_body_size=DEFAULTS.max_response_bytes,
        transport_security=security,
    )
    app.routes.extend([
        Route(DEFAULTS.health_path, health, methods=["GET"]),
        Route(DEFAULTS.readiness_path, readiness, methods=["GET"]),
    ])
    if settings.allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.allowed_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=[
                "Accept",
                "Content-Type",
                "MCP-Protocol-Version",
                "Mcp-Method",
                "Mcp-Name",
                "Mcp-Session-Id",
                "Last-Event-ID",
            ],
            expose_headers=["Mcp-Session-Id", "MCP-Protocol-Version", "Retry-After"],
        )
    return app


def run_http(settings: Settings) -> None:
    """Run the read-only service with bounded concurrency and graceful shutdown."""
    app = create_http_app(settings)
    sinapsis_logger.info(f"Starting MCP HTTP discovery on {settings.host}:{settings.port}{settings.path}")
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        proxy_headers=False,
        server_header=False,
        access_log=False,
        limit_concurrency=settings.concurrency,
        timeout_keep_alive=5,
        timeout_graceful_shutdown=settings.shutdown_timeout,
        lifespan="on",
    )

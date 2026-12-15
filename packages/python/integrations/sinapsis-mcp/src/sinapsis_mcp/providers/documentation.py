"""Public discovery via the documented Cloud documentation endpoints."""

import json
from urllib.parse import quote

import httpx

from sinapsis_mcp.models import Result, result
from sinapsis_mcp.settings import DEFAULTS


def path_segment(value: str) -> str:
    """Encode an identifier as exactly one safe URL path segment."""
    if (
        not value
        or value in {".", ".."}
        or any(character in value for character in "/\\%?#")
        or any(ord(character) < 32 for character in value)
    ):
        raise ValueError("Expected a single release or resource identifier.")
    return quote(value, safe="")


class DocumentationProvider:
    """Read-only public API adapter with no inherited account credentials."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        """Store the caller-managed HTTP client."""
        self.client = client

    async def _get(self, release: str, route: str, **params: str | int | None) -> Result:
        """Fetch a bounded JSON response, preserving API pagination."""
        path = f"/api/v1/documentation/releases/{path_segment(release)}/{route}"
        query = {key: value for key, value in params.items() if value is not None}
        try:
            async with self.client.stream("GET", path, params=query) as response:
                response.raise_for_status()
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(body) + len(chunk) > DEFAULTS.max_response_bytes:
                        raise ValueError("API response too large; request fewer items.")
                    body.extend(chunk)
        except httpx.HTTPStatusError as error:
            raise ValueError(f"Documentation API returned HTTP {error.response.status_code}.") from None
        except httpx.RequestError:
            raise ValueError("Documentation API is unavailable or the request timed out.") from None
        return result(f"documentation:{release}", json.loads(body))

    async def search_templates(
        self,
        release: str,
        query: str | None,
        package: str | None,
        category: str | None,
        tag: str | None,
        limit: int,
        offset: int,
    ) -> Result:
        """Find visible Templates using only supported documentation filters."""
        return await self._get(
            release, "templates", q=query, package=package, category=category, tag=tag, limit=limit, offset=offset
        )

    async def get_template(self, release: str, template_id: str) -> Result:
        """Retrieve a Template document using its catalogue identifier."""
        route = "/".join(path_segment(segment) for segment in template_id.split("/"))
        return await self._get(release, f"templates/{route}")

    async def list_packages(self, release: str, limit: int, offset: int) -> Result:
        """List visible packages without claiming an unsupported search filter."""
        return await self._get(release, "packages", limit=limit, offset=offset)

    async def search_documentation(self, release: str, query: str, limit: int, offset: int) -> Result:
        """Search articles and Templates through the existing documentation index."""
        return await self._get(release, "search", q=query, limit=limit, offset=offset)

    async def get_documentation(self, release: str, slug: str) -> Result:
        """Retrieve one article, preserving nested article slug segments."""
        route = "/".join(path_segment(segment) for segment in slug.split("/"))
        return await self._get(release, f"articles/{route}")

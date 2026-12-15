"""MCP-specific response envelope; upstream contracts remain unchanged."""

import json
from typing import Annotated, Any

from pydantic import BaseModel, Field, JsonValue, TypeAdapter

from sinapsis_mcp.settings import DEFAULTS

PageSize = Annotated[int, Field(ge=1, le=DEFAULTS.max_page_size)]
Offset = Annotated[int, Field(ge=0)]
Identifier = Annotated[str, Field(min_length=1, max_length=256)]
JobIdentifier = Annotated[str, Field(min_length=1, max_length=256, pattern=r"^[A-Za-z0-9_-]+$")]
Query = Annotated[str, Field(min_length=1, max_length=512)]
AgentDefinition = dict[str, Any]

_JSON_VALUE = TypeAdapter(JsonValue)
_ANY_VALUE = TypeAdapter(Any)


class Result(BaseModel):
    """Preserve the source and JSON payload without inventing registry fields."""

    source: str
    data: JsonValue


def result(source: str, value: object) -> Result:
    """Convert a JSON-compatible upstream response to a bounded MCP result.

    Args:
        source: Backend that produced the response.
        value: Upstream model or JSON-compatible value.

    Returns:
        Source-tagged result preserving upstream field names.

    Raises:
        ValueError: Response is too large or cannot be represented as JSON.
    """
    try:
        payload = _JSON_VALUE.validate_python(_ANY_VALUE.dump_python(value, mode="json"))
        size = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    except (ValueError, TypeError) as error:
        raise ValueError("The response is not JSON-compatible; retrieve binary artifacts through the SDK.") from error
    if size > DEFAULTS.max_response_bytes:
        raise ValueError("Response exceeds the MCP limit; reduce the page size or use the SDK for large results.")
    return Result(source=source, data=payload)

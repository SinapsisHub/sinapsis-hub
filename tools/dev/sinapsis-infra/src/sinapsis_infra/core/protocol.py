"""Select optional protocol serialization support without duplicating package dependencies."""

from enum import StrEnum

from sinapsis_infra.core.errors import MetadataError


class ProtocolExtra(StrEnum):
    """Public extras provided by sinapsis-protocol, plus the base-only selection."""

    NUMPY = "numpy"
    TORCH = "torch"
    PANDAS = "pandas"
    POLARS = "polars"
    CV2 = "cv2"
    ALL = "all"
    NONE = "none"


DEFAULT_PROTOCOL = (ProtocolExtra.ALL,)
PROTOCOL_PACKAGE = "sinapsis-protocol"


def protocol_extras(values: tuple[str, ...]) -> tuple[ProtocolExtra, ...]:
    """Validate and normalize selections for deterministic dependency identity."""
    if not values:
        raise MetadataError("protocol must select at least one extra; use 'none' for the base package")
    try:
        selected = {ProtocolExtra(value) for value in values}
    except ValueError as exc:
        choices = ", ".join(ProtocolExtra)
        raise MetadataError(f"Invalid protocol extra; choose from {choices}") from exc
    if len(selected) > 1 and selected.intersection({ProtocolExtra.ALL, ProtocolExtra.NONE}):
        raise MetadataError("protocol 'all' and 'none' must be selected individually")
    return tuple(sorted(selected))


def protocol_requirement(selection: tuple[ProtocolExtra, ...]) -> str:
    """Produce an ordinary package requirement; uv resolves the declared extras."""
    selection = protocol_extras(selection)
    extras = "" if selection == (ProtocolExtra.NONE,) else f"[{','.join(selection)}]"
    return f"{PROTOCOL_PACKAGE}{extras}>=1,<2"

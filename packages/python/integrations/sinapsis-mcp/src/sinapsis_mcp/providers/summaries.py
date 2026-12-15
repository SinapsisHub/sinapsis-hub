"""Bounded result summaries that avoid arbitrary binary or NumPy serialization."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sinapsis.data_transport import DataContainer


def container_summary(container: DataContainer | None) -> dict[str, object] | None:
    """Report packet counts and bounded text output from a DataContainer."""
    if container is None:
        return None
    fields = (
        "images",
        "audios",
        "texts",
        "llm_conversations",
        "files",
        "time_series",
        "data_frames",
        "binary_data",
        "generic_data",
    )
    texts = [packet.content for packet in container.texts[:10] if isinstance(packet.content, str)]
    return {
        "container_id": container.container_id,
        "packet_counts": {field: len(getattr(container, field)) for field in fields},
        "texts": [text[:2000] for text in texts],
        "text_truncated": len(container.texts) > 10 or any(len(text) > 2000 for text in texts),
    }

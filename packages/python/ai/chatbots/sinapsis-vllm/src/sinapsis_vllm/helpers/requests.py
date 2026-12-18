"""Small request-selection helpers shared by batch and streaming Templates."""
from collections.abc import Iterable
from copy import deepcopy
from typing import Any


def is_cache_hit(packet: Any) -> bool:
    """Match the existing chatbot base's semantic cache contract."""
    return packet.termination is not None and packet.termination.finish_reason == "cache_hit"


def pending_packets(packets: Iterable[Any]) -> list[Any]:
    """Keep original references and ordering for unresolved conversations."""
    return [packet for packet in packets if not is_cache_hit(packet)]


def aggregate_event(aggregate: Any, event: Any) -> Any:
    """Never mutate the incoming stream event or share its completion objects."""
    if aggregate is None:
        return deepcopy(event)
    aggregate.add(deepcopy(event), aggregate=True)
    return aggregate


def paired_outputs(packets: list[Any], outputs: list[Any]) -> list[tuple[Any, Any]]:
    """Reject malformed batches before mutating any original packet."""
    if len(outputs) != len(packets):
        raise RuntimeError(f"vLLM returned {len(outputs)} outputs for {len(packets)} requests")
    if any(not item.outputs for item in outputs):
        raise RuntimeError("vLLM returned a request without a completion")
    return list(zip(packets, outputs, strict=True))

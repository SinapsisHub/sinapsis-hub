"""Public API for the Sinapsis universal data transport protocol."""

from sinapsis_protocol.artifacts import ArtifactRef, ArtifactStore, LocalArtifactStore
from sinapsis_protocol.codecs import AdapterRegistry, AdapterSpec, default_registry
from sinapsis_protocol.container import (
    SerializationConfig,
    deserialize,
    deserialize_data_container,
    serialize,
    serialize_data_container,
)
from sinapsis_protocol.errors import (
    ArtifactError,
    InvalidPacketError,
    InvalidPayloadError,
    PayloadTooLargeError,
    ProtocolError,
    UnsupportedProtocolVersionError,
    UnsupportedTypeError,
)
from sinapsis_protocol.wire import (
    PROTOCOL_EXT_CODE,
    PROTOCOL_MAJOR,
    PROTOCOL_MINOR,
    PROTOCOL_NAME,
    AgentStatus,
    EventType,
    PayloadCodec,
    PayloadKind,
    ProtocolSentinel,
    RequestType,
    WireKind,
    decode_sentinel,
    encode_sentinel,
    is_sentinel_packet,
    split_websocket_frame,
)
from sinapsis_protocol.wire.envelope import EnvelopeError, SSEEnvelope, deserialize_sse_envelope, serialize_sse_envelope

__version__ = "0.1.0"

__all__ = [
    "PROTOCOL_EXT_CODE",
    "PROTOCOL_MAJOR",
    "PROTOCOL_MINOR",
    "PROTOCOL_NAME",
    "AdapterRegistry",
    "AdapterSpec",
    "AgentStatus",
    "ArtifactError",
    "ArtifactRef",
    "ArtifactStore",
    "EnvelopeError",
    "EventType",
    "InvalidPacketError",
    "InvalidPayloadError",
    "LocalArtifactStore",
    "PayloadCodec",
    "PayloadKind",
    "PayloadTooLargeError",
    "ProtocolError",
    "ProtocolSentinel",
    "RequestType",
    "SSEEnvelope",
    "SerializationConfig",
    "UnsupportedProtocolVersionError",
    "UnsupportedTypeError",
    "WireKind",
    "decode_sentinel",
    "default_registry",
    "deserialize",
    "deserialize_data_container",
    "deserialize_sse_envelope",
    "encode_sentinel",
    "is_sentinel_packet",
    "serialize",
    "serialize_data_container",
    "serialize_sse_envelope",
    "split_websocket_frame",
]

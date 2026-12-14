import numpy as np
from sinapsis.data_transport import DataContainer, ImagePacket

from sinapsis_protocol import (
    AgentStatus,
    EnvelopeError,
    EventType,
    RequestType,
    SSEEnvelope,
    deserialize_sse_envelope,
    serialize_sse_envelope,
)


def test_sse_envelope_roundtrip_with_data():
    data = DataContainer(images=[ImagePacket(content=np.arange(12, dtype=np.float32).reshape(3, 4))])
    envelope = SSEEnvelope(
        agent_id="agent-1",
        agent_status=AgentStatus.RUNNING,
        data=data,
        errors=(EnvelopeError(code="warning", message="partial result"),),
        event_type=EventType.DATA,
        request_type=RequestType.STREAM,
        job_id="job-123",
    )

    restored = deserialize_sse_envelope(serialize_sse_envelope(envelope))

    assert restored.agent_id == "agent-1"
    assert restored.agent_status is AgentStatus.RUNNING
    assert restored.event_type is EventType.DATA
    assert restored.request_type is RequestType.STREAM
    assert restored.job_id == "job-123"
    assert restored.errors == envelope.errors
    assert isinstance(restored.data, DataContainer)
    assert isinstance(restored.data.images[0], ImagePacket)
    np.testing.assert_array_equal(restored.data.images[0].content, data.images[0].content)


def test_sse_envelope_without_data():
    envelope = SSEEnvelope(
        agent_id="agent-1", agent_status=AgentStatus.COMPLETED, event_type=EventType.COMPLETE, job_id="job-123"
    )

    restored = deserialize_sse_envelope(serialize_sse_envelope(envelope))

    assert restored.data is None
    assert restored.event_type is EventType.COMPLETE
    assert restored.job_id == "job-123"

from sinapsis_protocol.artifacts.ref import ArtifactRef
from sinapsis_protocol.wire.constants import PayloadCodec, PayloadKind
from sinapsis_protocol.wire.format import model_from_wire, model_to_wire
from sinapsis_protocol.wire.models import ArtifactPayload, Payload, PayloadDescriptor, TransportValue


def test_typed_wire_models_roundtrip_and_extras():
    artifact = ArtifactRef("a1", "file.bin", 3, "abc", extras={"future": "value"})
    value = TransportValue(
        descriptor=PayloadDescriptor("array", 1, "numpy", PayloadCodec.RAW),
        metadata=__import__("sinapsis_protocol.wire.models", fromlist=["ArrayMetadata"]).ArrayMetadata(
            shape=(3,), dtype="<u1", extras={"future_field": 7}
        ),
        payload=Payload(kind=PayloadKind.ARTIFACT, artifact=ArtifactPayload(artifact)),
    )
    wire = model_to_wire(value)
    assert wire["descriptor"]["kind"] == "array"
    restored_artifact = model_from_wire(ArtifactRef, wire["payload"]["artifact"]["artifact"])
    assert restored_artifact.extras["future"] == "value"

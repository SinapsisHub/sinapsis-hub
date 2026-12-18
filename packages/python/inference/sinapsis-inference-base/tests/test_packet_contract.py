"""Use actual framework packets; only the execution backend is a test double."""
import numpy as np
import pytest

pytest.importorskip("sinapsis")
from sinapsis.data_transport import DataContainer, ImagePacket, TextPacket
from sinapsis.template import OutputTypes, TemplateMetadata, UIPropertiesMetadata
from sinapsis_inference_base.base import GraphInferenceBase


class LocalRuntime:
    def run(self, inputs):
        return {"result": inputs["images"] + inputs["tokens"]}

    def close(self):
        pass


class ExampleInference(GraphInferenceBase):
    UIProperties = UIPropertiesMetadata(output_type=OutputTypes.MULTIMODAL, tags=["Inference"])
    def load_runtime(self):
        return LocalRuntime()


def make(**attrs):
    return ExampleInference({"model_path": "unused", "metadata": TemplateMetadata(template_instance_name="Infer", agent_name="test"),
        "input_bindings": {"images": {"collection": "images"}, "tokens": {"collection": "texts", "index": 0}}, **attrs})


def test_multiple_packets_multimodal_broadcast():
    images = [ImagePacket(content=np.full((2, 2), i, dtype=np.float32)) for i in (1, 2)]
    text = TextPacket(content=np.ones((2, 2), dtype=np.float32))
    container = DataContainer(images=images, texts=[text])
    model = make()
    try:
        assert model.execute(container) is container
        assert all(a is b for a,b in zip(container.images, images, strict=True))
        assert container.texts[0] is text and not container.generic_data
        np.testing.assert_array_equal(images[0].content, 2)
        np.testing.assert_array_equal(images[1].content, 3)
        np.testing.assert_array_equal(text.content, 1)
    finally:
        model._shut_down()


def test_aligned_length_error_and_empty():
    model = make(input_bindings={"images": {"collection": "images"}, "tokens": {"collection": "texts"}})
    assert model.execute(DataContainer()).images == []
    with pytest.raises(ValueError, match="equal"):
        model.execute(DataContainer(images=[ImagePacket(content=np.ones((2,2)))]))
    assert model._runtime is None


def test_override_pre_and_post_hooks():
    class Custom(ExampleInference):
        def pre_process_data(self, container):
            return {"images": container.images[0].content, "tokens": container.texts[0].content}
        def post_process_data(self, container, outputs):
            container.texts.append(TextPacket(content=outputs[0]["result"]))
            return container
    model = Custom({"model_path": "unused", "metadata": TemplateMetadata(template_instance_name="Custom", agent_name="test")})
    original = np.ones((2,2), dtype=np.float32)
    container = DataContainer(images=[ImagePacket(content=original)], texts=[TextPacket(content=original)])
    try:
        assert model.execute(container) is container
        np.testing.assert_array_equal(container.texts[1].content, 2)
        assert container.images[0].content is original
    finally:
        model._shut_down()


def test_numpy_udt_roundtrip_after_inference():
    protocol = pytest.importorskip("sinapsis_protocol")
    container = DataContainer(images=[ImagePacket(content=np.ones((2,2), dtype=np.float32))],
                              texts=[TextPacket(content=np.ones((2,2), dtype=np.float32))])
    model = make()
    try:
        model.execute(container)
        decoded = protocol.deserialize_data_container(protocol.serialize_data_container(container))
        assert isinstance(decoded, DataContainer)
        assert isinstance(decoded.images[0], ImagePacket) and isinstance(decoded.texts[0], TextPacket)
        assert decoded.images[0].content.dtype == np.float32
        np.testing.assert_array_equal(decoded.images[0].content, container.images[0].content)
        np.testing.assert_array_equal(decoded.texts[0].content, container.texts[0].content)
    finally:
        model._shut_down()

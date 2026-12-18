"""Exercise optimized packet bindings with real Sinapsis packets and a local test runtime."""

from typing import Any

import numpy as np
import pytest

from sinapsis.data_transport import DataContainer, ImagePacket, TextPacket
from sinapsis.template import OutputTypes, TemplateMetadata, UIPropertiesMetadata
from sinapsis_inference_base.base import GraphInferenceBase


class IdentityRuntime:
    """Return the input array by reference."""

    def run(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Return the bound input without a copy."""
        return {"result": inputs["images"]}

    def close(self) -> None:
        """Release the test runtime."""


class SingleBindingInference(GraphInferenceBase):
    """Use the real inference template with a lightweight runtime."""

    UIProperties = UIPropertiesMetadata(output_type=OutputTypes.MULTIMODAL, tags=["Inference"])

    def load_runtime(self) -> IdentityRuntime:
        """Load the test runtime."""
        return IdentityRuntime()


def make(**attrs: Any) -> SingleBindingInference:
    """Construct a template with the default single image binding."""
    return SingleBindingInference({
        "model_path": "unused",
        "metadata": TemplateMetadata(template_instance_name="Infer", agent_name="test"),
        **attrs,
    })


@pytest.mark.parametrize("index", [None, 0, 1])
def test_single_input_binding(index: int | None) -> None:
    """Preserve packet order, indexed selection, and array identity."""
    arrays = [np.full((2, 2), i, dtype=np.float32) for i in (1, 2)]
    container = DataContainer(images=[ImagePacket(content=array) for array in arrays])
    model = make(input_bindings={"images": {"collection": "images", "index": index}})
    inputs = model.pre_process_data(container)
    expected = arrays if index is None else [arrays[index]]
    assert len(inputs) == len(expected)
    assert all(call["images"] is array for call, array in zip(inputs, expected, strict=True))


def test_empty_and_missing_index() -> None:
    """Keep empty-container no-ops and validate missing fixed indices."""
    model = make(input_bindings={"images": {"collection": "images", "index": 1}})
    assert model.execute(DataContainer()).images == []
    assert model._runtime is None
    with pytest.raises(ValueError, match=r"Missing packet images\[1\]"):
        model.execute(DataContainer(images=[ImagePacket(content=np.zeros((2, 2)))]))
    assert model._runtime is None


@pytest.mark.parametrize("name", [None, "result"])
@pytest.mark.parametrize("index", [None, 1])
def test_single_output_binding(name: str | None, index: int | None) -> None:
    """Replace only the selected packet's content, preserving identities."""
    images = [ImagePacket(content=np.full((2, 2), i, dtype=np.float32)) for i in (1, 2)]
    text = TextPacket(content="unchanged")
    container = DataContainer(images=images, texts=[text])
    position = 0 if index is None else index
    other = images[1 - position].content
    result = np.zeros((2, 2), dtype=np.float32)
    model = make(output_bindings=[{"name": name, "collection": "images", "index": index}])
    assert model.post_process_data(container, [{"result": result}]) is container
    assert container.images[position] is images[position]
    assert container.images[position].content is result
    assert container.images[1 - position].content is other
    assert container.texts[0] is text
    assert not container.generic_data


@pytest.mark.parametrize(
    ("binding", "output", "message"),
    [
        ({"name": "wrong"}, {"result": 1}, "Bind every model output"),
        ({}, {}, "Bind every model output"),
        ({}, {"result": 1, "extra": 2}, "Bind every model output"),
        ({"name": "result"}, {"result": 1, "extra": 2}, "Bind every model output"),
        ({"index": 2}, {"result": 1}, "Missing output target"),
    ],
)
def test_invalid_single_output_is_atomic(binding: dict[str, Any], output: dict[str, Any], message: str) -> None:
    """Reject mismatched outputs before touching packet contents."""
    original = np.ones((2, 2), dtype=np.float32)
    container = DataContainer(images=[ImagePacket(content=original)])
    model = make(output_bindings=[binding])
    with pytest.raises(ValueError, match=message):
        model.post_process_data(container, [output])
    assert container.images[0].content is original


def test_multiple_outputs_to_one_packet_are_rejected() -> None:
    """Retain atomic validation of duplicate packet targets in the general path."""
    original = np.ones((2, 2), dtype=np.float32)
    container = DataContainer(images=[ImagePacket(content=original)])
    model = make(output_bindings=[{"collection": "images", "index": 0}])
    with pytest.raises(ValueError, match="Multiple outputs target the same packet"):
        model.post_process_data(container, [{"result": original * 2}, {"result": original * 3}])
    assert container.images[0].content is original


def test_persistent_single_binding_execution() -> None:
    """Reuse a loaded runtime over independent containers without copying arrays."""
    model = make()
    try:
        for _ in range(2):
            array = np.ones((2, 2), dtype=np.float32)
            packet = ImagePacket(content=array)
            container = DataContainer(images=[packet])
            runtime = model._runtime
            assert model.execute(container) is container
            assert container.images[0] is packet
            assert packet.content is array
            assert model._runtime is not None
            if runtime is not None:
                assert model._runtime is runtime
    finally:
        model._shut_down()
    assert model._runtime is None

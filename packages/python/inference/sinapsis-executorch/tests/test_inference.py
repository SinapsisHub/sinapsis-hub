"""Real framework lifecycle and selectable hardware-backed numerical test."""
import json
import os
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.integration
def test_template_lifecycle(monkeypatch):
    pytest.importorskip("sinapsis")
    from sinapsis.data_transport import DataContainer
    from sinapsis.template import TemplateMetadata
    from sinapsis_executorch.templates import ExecuTorchInference
    import yaml
    from importlib.resources import files

    item = yaml.safe_load(files("sinapsis_executorch").joinpath("configs/executorchinference.yaml").read_text())["templates"][-1]
    attrs = item["attributes"] | {"metadata": TemplateMetadata(template_instance_name="Infer", agent_name="test")}
    calls = []
    class Runtime:
        def run(self, inputs):
            calls.append("run")
            return {"y": inputs["images"] + 1}
        def close(self):
            calls.append("close")
    def load(_):
        calls.append("load")
        return Runtime()
    monkeypatch.setattr(ExecuTorchInference, "load_runtime", load)
    instance = ExecuTorchInference(attrs)
    empty = DataContainer()
    assert instance.execute(empty) is empty and not calls
    from sinapsis.data_transport import ImagePacket, TextPacket
    for _ in range(2):
        image = ImagePacket(content=np.ones((1, 2), dtype=np.float32))
        text = TextPacket(content="unrelated")
        container = DataContainer(images=[image], texts=[text])
        assert instance.execute(container) is container
        assert container.images[0] is image and container.texts[0] is text
        np.testing.assert_array_equal(image.content, [[2, 2]])
        assert not container.generic_data
    assert calls == ["load", "run", "run"]
    instance._shut_down()
    instance._shut_down()
    assert calls[-1] == "close" and calls.count("close") == 1


@pytest.mark.integration
def test_real_runtime():
    """Set SINAPSIS_TEST_PACKAGE, MODEL, INPUTS, REFERENCE, OPTIONS; selected test never skips SDK failures."""
    if os.getenv("SINAPSIS_TEST_PACKAGE") != "sinapsis-executorch" or not os.getenv("SINAPSIS_TEST_INPUTS"):
        pytest.skip("Select a real backend with SINAPSIS_TEST_PACKAGE")
    from sinapsis_executorch.runtime import ModelRuntime

    model = Path(os.environ["SINAPSIS_TEST_MODEL"]).resolve(strict=True)
    options = json.loads(os.getenv("SINAPSIS_TEST_OPTIONS", "{}"))
    with np.load(os.environ["SINAPSIS_TEST_INPUTS"], allow_pickle=False) as data:
        inputs = {name: data[name] for name in data.files}
    with np.load(os.environ["SINAPSIS_TEST_REFERENCE"], allow_pickle=False) as data:
        reference = {name: data[name] for name in data.files}
    runtime = ModelRuntime(model, **options)
    try:
        first = runtime.run(inputs)
        snapshot = {name: value.copy() for name, value in first.items()}
        second = runtime.run(inputs)
        assert first.keys() == reference.keys() == second.keys()
        for name in reference:
            np.testing.assert_allclose(first[name], snapshot[name])
            np.testing.assert_allclose(second[name], reference[name],
                rtol=float(os.getenv("SINAPSIS_TEST_RTOL", "0.001")), atol=float(os.getenv("SINAPSIS_TEST_ATOL", "0.0001")))
    finally:
        runtime.close()


@pytest.mark.integration
@pytest.mark.parametrize("image_template", [False, True])
def test_real_model_packets(image_template):
    if os.getenv("SINAPSIS_TEST_PACKAGE") != "sinapsis-executorch" or not os.getenv("SINAPSIS_TEST_FIXTURES"):
        pytest.skip("Select package and prepared fixture directory")
    from importlib.resources import files
    import yaml
    from sinapsis.data_transport import DataContainer, ImagePacket, TextPacket
    from sinapsis.template import TemplateMetadata
    from sinapsis_executorch import templates

    root = Path(os.environ["SINAPSIS_TEST_FIXTURES"]).resolve(strict=True)
    config = "executorch" + ("imageinference.yaml" if image_template else "inference.yaml")
    item = yaml.safe_load(files("sinapsis_executorch").joinpath("configs", config).read_text())["templates"][-1]
    attrs = item["attributes"]
    attrs["model_path"] = str(Path(os.environ.get("SINAPSIS_TEST_MODEL", root / attrs["model_path"])).resolve(strict=True))
    attrs.update(json.loads(os.getenv("SINAPSIS_TEST_TEMPLATE_OPTIONS", "{}")))
    with np.load(root / "data/mobilenet_inputs.npz", allow_pickle=False) as data:
        assert len(data.files) == 1
        input_name = os.getenv("SINAPSIS_TEST_INPUT_NAME", data.files[0])
        tensor = data[data.files[0]]
    with np.load(root / "data/mobilenet_reference.npz", allow_pickle=False) as data:
        assert len(data.files) == 1, "Use a task-specific postprocessor for multi-output models"
        expected = data[data.files[0]]
    if image_template:
        attrs["input_name"] = input_name
        content = tensor[0] if "mobilenet" == "keras" else tensor[0].transpose(1, 2, 0)
    else:
        attrs["input_bindings"] = {input_name: {"collection": "images"}}
        content = tensor
    attrs["metadata"] = TemplateMetadata(template_instance_name="Infer", agent_name="model_test")
    instance = getattr(templates, item["class_name"])(attrs)
    packets = [ImagePacket(content=content.copy()), ImagePacket(content=content.copy())]
    text = TextPacket(content="unchanged")
    container = DataContainer(images=packets, texts=[text])
    if os.getenv("SINAPSIS_TEST_PREPROCESSING") == "1":
        import cv2
        from sinapsis.data_transport import ImageColor
        from sinapsis_generic_data_tools import templates as generic_tools
        from sinapsis_tensor_tools import templates as tensor_tools
        photo = cv2.imread(str(root / "images/mobilenet/sample.png"))
        assert photo is not None
        for packet in packets:
            packet.content = photo.copy()
            # cv2.imread returns BGR, unlike FolderImageDatasetCV2 (RGB).
            packet.color_space = ImageColor.BGR
        config_data = yaml.safe_load(files("sinapsis_executorch").joinpath("configs", config).read_text())
        for step in config_data["templates"][2:-1]:
            namespace = generic_tools if step["class_name"] == "ImageColorConversionNumpy" else tensor_tools
            transform = getattr(namespace, step["class_name"])(step["attributes"] | {
                "metadata": TemplateMetadata(template_instance_name=step["template_name"], agent_name="model_test")})
            assert transform.execute(container) is container
        for packet in packets:
            assert packet.color_space == ImageColor.RGB
            np.testing.assert_allclose(packet.content, content, rtol=1e-5, atol=1e-6)
    try:
        assert instance.execute(container) is container
        assert all(actual is original for actual, original in zip(container.images, packets, strict=True))
        assert container.texts[0] is text and not container.generic_data
        for packet in packets:
            np.testing.assert_allclose(packet.content, expected,
                rtol=float(os.getenv("SINAPSIS_TEST_RTOL", "0.01")),
                atol=float(os.getenv("SINAPSIS_TEST_ATOL", "0.001")))
        saved = packets[0].content.copy()
        instance.execute(DataContainer(images=[ImagePacket(content=content.copy())]))
        np.testing.assert_array_equal(packets[0].content, saved)
    finally:
        instance._shut_down()

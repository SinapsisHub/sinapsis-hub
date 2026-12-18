import numpy as np
import pytest

pytest.importorskip("sinapsis")
from sinapsis.data_transport import DataContainer, ImagePacket, TextPacket
from sinapsis.template import TemplateMetadata
from sinapsis_tensor_tools import templates


def make(name, **attrs):
    return getattr(templates, name)({"metadata": TemplateMetadata(template_instance_name=name, agent_name="test"), **attrs})


def test_numpy_composition():
    packets = [ImagePacket(content=np.full((2, 3, 3), i, dtype=np.uint8)) for i in (10, 20)]
    text = TextPacket(content="untouched")
    data = DataContainer(images=packets, texts=[text])
    for template in (make("TensorCast"), make("TensorNormalize", scale=0.1), make("TensorPermute", axes=[2, 0, 1]), make("TensorReshape", shape=[1,3,2,3])):
        assert template.execute(data) is data
    assert data.images[0] is packets[0] and data.texts[0] is text
    np.testing.assert_allclose(data.images[1].content, 2)
    assert not data.generic_data


def test_cpu_dlpack_and_torch_roundtrip():
    torch = pytest.importorskip("torch")
    original = np.arange(6, dtype=np.float32).reshape(2,3)
    data = DataContainer(images=[ImagePacket(content=original)])
    make("DLPackToTorch").execute(data)
    assert data.images[0].content.data_ptr() == original.ctypes.data
    make("TensorToDevice", device="cpu").execute(data)
    make("TorchToNumPy").execute(data)
    np.testing.assert_array_equal(data.images[0].content, original)
    assert not np.shares_memory(data.images[0].content, original)


def test_cpu_dlpack_numpy():
    original = np.arange(4, dtype=np.float32)
    data = DataContainer(images=[ImagePacket(content=original)])
    make("DLPackToNumPy").execute(data)
    assert not np.shares_memory(data.images[0].content, original)


def test_packaged_configs():
    import yaml
    from importlib.resources import files
    from sinapsis.agent import generic_agent_schema_builder
    for path in files("sinapsis_tensor_tools").joinpath("configs").iterdir():
        config = yaml.safe_load(path.read_text())
        for item in config["templates"]:
            if item["class_name"] in templates.__all__:
                getattr(templates, item["class_name"]).AttributesBaseModel.model_validate(item["attributes"])
        assert generic_agent_schema_builder(config) is not None

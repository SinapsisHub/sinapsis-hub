"""Check TensorRT builder precision configuration without requiring CUDA."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sinapsis_framework_converter.backends.onnx import tensorrt
from sinapsis_framework_converter.schemas import ONNXTRTConverterArgs


@pytest.mark.parametrize("allow_tf32", [True, False])
def test_tf32_builder_flag(tmp_path, monkeypatch, allow_tf32):
    builder = Mock()
    network = builder.create_network.return_value
    network.num_inputs = 0
    builder.build_serialized_network.return_value = b"engine"
    parser = Mock()
    parser.parse_from_file.return_value = True
    config = builder.create_builder_config.return_value
    flag = object()
    trt = SimpleNamespace(
        Logger=Mock(), Builder=Mock(return_value=builder),
        NetworkDefinitionCreationFlag=SimpleNamespace(STRONGLY_TYPED=0),
        OnnxParser=Mock(return_value=parser),
        MemoryPoolType=SimpleNamespace(WORKSPACE=0),
        BuilderFlag=SimpleNamespace(TF32=flag), Runtime=Mock(),
    )
    monkeypatch.setitem(sys.modules, "tensorrt", trt)
    output = tmp_path / "model.engine"
    tensorrt(tmp_path / "model.onnx", output, ONNXTRTConverterArgs(allow_tf32=allow_tf32))
    if allow_tf32:
        config.set_flag.assert_called_once_with(flag)
        config.clear_flag.assert_not_called()
    else:
        config.clear_flag.assert_called_once_with(flag)
        config.set_flag.assert_not_called()
    assert output.read_bytes() == b"engine"


def test_tf32_default():
    assert ONNXTRTConverterArgs().allow_tf32 is True

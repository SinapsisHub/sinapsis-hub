"""Verify Torch-TensorRT precision settings without native SDKs."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sinapsis_framework_converter.backends import pytorch
from sinapsis_framework_converter.schemas import TorchTRTConverterArgs


@pytest.mark.parametrize("allow_tf32", [True, False])
def test_torch_tensorrt_precision(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, allow_tf32: bool) -> None:
    """Translate the explicit TF32 policy to the Dynamo compiler flag."""
    program = SimpleNamespace(example_inputs=((object(),), {}))
    compile_mock = Mock()
    save_mock = Mock()
    monkeypatch.setattr(pytorch, "load_program", lambda _source: program)
    monkeypatch.setitem(sys.modules, "torch_tensorrt", SimpleNamespace(
        dynamo=SimpleNamespace(compile=compile_mock), save=save_mock
    ))
    args = TorchTRTConverterArgs(allow_tf32=allow_tf32)
    output = tmp_path / "output.pt2"
    pytorch.torch_trt(tmp_path / "source.pt2", output, args)
    assert compile_mock.call_args.kwargs["disable_tf32"] is not allow_tf32
    assert args.model_dump()["allow_tf32"] is allow_tf32
    save_mock.assert_called_once_with(compile_mock.return_value, str(output),
        output_format="exported_program", inputs=program.example_inputs[0])

"""ModelOpt command wiring and cache behaviour, without optional SDK imports."""
from pathlib import Path
import subprocess
import sys

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from sinapsis_framework_converter.backends import onnx_modelopt as backend
from sinapsis_framework_converter.cli import app
from sinapsis_framework_converter.schemas import ONNXModelAutoCasterArgs, ONNXModelOptQuantizerArgs
from sinapsis_framework_converter.service import ensure_converted


@pytest.fixture
def recorder(tmp_path, monkeypatch):
    source = tmp_path / "source.onnx"
    source.write_bytes(b"original")
    calls = []
    monkeypatch.setattr(backend, "_onnx_external_files", lambda path: [])
    monkeypatch.setattr("sinapsis_framework_converter.helpers.fingerprint._onnx_external_files", lambda path: [])
    monkeypatch.setattr(backend, "_validate_output", lambda *args: None)

    def run(command, *, stdout_to_stderr):
        assert stdout_to_stderr
        assert command[0] == sys.executable
        calls.append(command)
        staged = Path(command[command.index("--onnx_path") + 1])
        assert staged != source and staged.read_bytes() == b"original"
        staged.write_bytes(b"modified by sdk")
        staged.with_name("temporary.onnx").write_bytes(b"intermediate")
        Path(command[command.index("--output_path") + 1]).write_bytes(b"optimized")

    monkeypatch.setattr(backend, "run_tool", run)
    return source, calls


def test_autocast_defaults_and_source_isolation(tmp_path, recorder):
    source, calls = recorder
    output = tmp_path / "fp16.onnx"
    ensure_converted("onnx-autocast", source, output, policy="force")
    assert source.read_bytes() == b"original"
    assert output.read_bytes() == b"optimized"
    assert calls[0][2] == "modelopt.onnx.autocast"
    assert "--keep_io_types" in calls[0]
    assert "--low_precision_type" in calls[0] and "fp16" in calls[0]
    assert not (tmp_path / "temporary.onnx").exists()


@pytest.mark.parametrize("mode,method", [("int8", "entropy"), ("fp8", "max")])
def test_quantization_modes_and_defaults(tmp_path, recorder, mode, method):
    source, calls = recorder
    data = tmp_path / "calibration.npz"
    data.write_bytes(b"samples")
    options = ONNXModelOptQuantizerArgs(calibration_data_path=data, quantize_mode=mode)
    backend.quantize(source, tmp_path / "result.onnx", options)
    command = calls[0]
    assert command[2] == "modelopt.onnx.quantization"
    assert command[command.index("--quantize_mode") + 1] == mode
    assert command[command.index("--calibration_method") + 1] == method
    assert command[command.index("--high_precision_dtype") + 1] == "fp32"
    assert command[command.index("--calibration_data_path") + 1] == str(data)
    assert "--trust_calibration_data" not in command
    assert "--direct_io_types" not in command


def test_calibration_required_and_cache_invalidated(tmp_path, recorder):
    source, calls = recorder
    with pytest.raises(ValidationError):
        ONNXModelOptQuantizerArgs()
    data = tmp_path / "calibration.npz"
    data.write_bytes(b"v1")
    output = tmp_path / "int8.onnx"
    opts = {"calibration_data_path": str(data)}
    assert not ensure_converted("onnx-modelopt-quantize", source, output, opts, "if_missing").cached
    assert ensure_converted("onnx-modelopt-quantize", source, output, opts, "if_missing").cached
    data.write_bytes(b"v2")
    assert not ensure_converted("onnx-modelopt-quantize", source, output, opts, "if_missing").cached
    assert len(calls) == 2


def test_sdk_failure_preserves_artifact(tmp_path, recorder, monkeypatch):
    source, _ = recorder
    output = tmp_path / "fp16.onnx"
    output.write_bytes(b"previous")
    def fail(command, **kwargs):
        raise subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(backend, "run_tool", fail)
    with pytest.raises(RuntimeError, match="ModelOpt failed"):
        ensure_converted("onnx-autocast", source, output, policy="force")
    assert output.read_bytes() == b"previous"


def test_cli_uses_same_routes(tmp_path, recorder):
    source, calls = recorder
    runner = CliRunner()
    result = runner.invoke(app, ["optimize", "--route", "onnx-autocast", "--source", str(source),
                                 "--output", str(tmp_path / "fp16.onnx")])
    assert result.exit_code == 0, result.output
    calibration = tmp_path / "calibration.npz"
    calibration.write_bytes(b"samples")
    result = runner.invoke(app, ["quantize", "--route", "onnx-modelopt-quantize", "--source", str(source),
                                 "--output", str(tmp_path / "int8.onnx"),
                                 "--option", f"calibration_data_path={calibration}"])
    assert result.exit_code == 0, result.output
    assert len(calls) == 2


def test_external_input_and_invalid_calibration_rejected(tmp_path, recorder, monkeypatch):
    source, calls = recorder
    monkeypatch.setattr(backend, "_onnx_external_files", lambda path: [tmp_path / "weights.bin"])
    with pytest.raises(ValueError, match="self-contained"):
        backend.autocast(source, tmp_path / "out.onnx", ONNXModelAutoCasterArgs())
    invalid = tmp_path / "calibration.pkl"
    invalid.write_bytes(b"not accepted")
    with pytest.raises(ValueError, match="NPZ or NPY"):
        backend.quantize(source, tmp_path / "out.onnx", ONNXModelOptQuantizerArgs(calibration_data_path=invalid))
    assert not calls


def test_onnx_validation_rejects_unmodified_graph(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import helper, TensorProto
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])
    graph = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "identity", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)])
    path = tmp_path / "model.onnx"
    onnx.save(model, path)
    with pytest.raises(ValueError, match="FP16|fp16"):
        backend._validate_output(path, path, True, "fp16")
    with pytest.raises(ValueError, match="Q/DQ"):
        backend._validate_output(path, path, True, "int8")


def test_onnx_validation_accepts_explicit_precision_and_rejects_wrong_mode(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])

    def save(name, nodes, initializers=()):
        graph = helper.make_graph(nodes, name, [x], [y], initializer=list(initializers))
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)])
        path = tmp_path / f"{name}.onnx"
        onnx.save(model, path)
        return path

    source = save("source", [helper.make_node("Identity", ["x"], ["y"])])
    fp16 = save("fp16", [helper.make_node("Cast", ["x"], ["half"], to=TensorProto.FLOAT16),
                         helper.make_node("Cast", ["half"], ["y"], to=TensorProto.FLOAT)])
    int8 = save("int8", [helper.make_node("QuantizeLinear", ["x", "scale", "zero"], ["q"]),
                         helper.make_node("DequantizeLinear", ["q", "scale", "zero"], ["y"])],
                [helper.make_tensor("scale", TensorProto.FLOAT, [], [0.1]),
                 helper.make_tensor("zero", TensorProto.INT8, [], [0])])
    backend._validate_output(source, fp16, True, "fp16")
    backend._validate_output(source, int8, True, "int8")
    with pytest.raises(ValueError, match="fp8 Q/DQ"):
        backend._validate_output(source, int8, True, "fp8")

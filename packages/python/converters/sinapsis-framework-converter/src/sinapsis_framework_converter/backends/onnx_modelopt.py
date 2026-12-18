"""ModelOpt ONNX preparation, isolated from TensorRT inference and HF optimization."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from sinapsis_framework_converter.helpers.fingerprint import _onnx_external_files
from sinapsis_framework_converter.helpers.tools import run_tool
from sinapsis_framework_converter.schemas import ONNXModelAutoCasterArgs, ONNXModelOptQuantizerArgs


def _validate_output(source: Path, output: Path, preserve_io: bool, precision: str) -> None:
    """Verify self-contained ONNX and optional public I/O type preservation."""
    import onnx

    if _onnx_external_files(output):
        raise ValueError("ModelOpt emitted external weights; this route requires a self-contained ONNX file")
    onnx.checker.check_model(str(output))
    graph = onnx.load(str(output), load_external_data=False).graph
    target = getattr(onnx.TensorProto, {"fp16": "FLOAT16", "bf16": "BFLOAT16",
                                       "int8": "INT8", "fp8": "FLOAT8E4M3FN"}[precision])
    types = {tensor.name: tensor.data_type for tensor in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant" and node.output:
            for attribute in node.attribute:
                if attribute.name == "value" and attribute.HasField("t"):
                    types[node.output[0]] = attribute.t.data_type
    if precision in {"int8", "fp8"}:
        ops = {node.op_type for node in graph.node}
        quantized = any(node.op_type == "QuantizeLinear" and len(node.input) >= 3
                        and types.get(node.input[2]) == target for node in graph.node)
        if not {"QuantizeLinear", "DequantizeLinear"} <= ops or not quantized:
            raise ValueError(f"ModelOpt did not emit expected explicit {precision} Q/DQ nodes")
    elif target not in types.values() and not any(
        node.op_type == "Cast" and any(a.name == "to" and a.i == target for a in node.attribute)
        for node in graph.node
    ):
        raise ValueError(f"ModelOpt did not emit any {precision} weights or casts")
    if preserve_io:
        def signature(path: Path):
            graph = onnx.load(str(path), load_external_data=False).graph
            return [[(value.name, value.type.tensor_type.elem_type) for value in values]
                    for values in (graph.input, graph.output)]

        if signature(source) != signature(output):
            raise ValueError("ModelOpt changed the model input/output names or element types")


def _convert(source: Path, output: Path, module: str, flags: list[str], preserve_io: bool, precision: str) -> None:
    """Run the documented SDK CLI in the current interpreter on an isolated source copy."""
    if source.suffix.lower() != ".onnx" or not source.is_file():
        raise ValueError("Expected a local ONNX file")
    if _onnx_external_files(source):
        raise ValueError("ModelOpt file routes require self-contained ONNX input; consolidate external weights first")
    # ModelOpt may generate temporary files beside its input. Never allow that to mutate
    # the caller's model or leave sidecars in the artifact publication directory.
    with tempfile.TemporaryDirectory(prefix="sinapsis-modelopt-") as directory:
        work = Path(directory)
        staged_source, staged_output = work / "source.onnx", work / "optimized.onnx"
        shutil.copyfile(source, staged_source)
        command = [sys.executable, "-m", module, "--onnx_path", str(staged_source),
                   "--output_path", str(staged_output), *flags]
        try:
            run_tool(command, stdout_to_stderr=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"ModelOpt failed (exit {exc.returncode}); check SDK installation and logs") from exc
        _validate_output(source, staged_output, preserve_io, precision)
        shutil.copyfile(staged_output, output)


def _exclusions(flags: list[str], nodes: list[str], ops: list[str], per_node: bool) -> None:
    if nodes:
        flags.extend(["--nodes_to_exclude", *nodes])
    if ops:
        flags.extend(["--op_types_to_exclude", *ops])
    if per_node:
        flags.append("--calibrate_per_node")


def autocast(source: Path, output: Path, args: ONNXModelAutoCasterArgs) -> None:
    """Apply ModelOpt mixed-precision casting while retaining I/O types by default."""
    flags = ["--low_precision_type", args.low_precision_type, "--providers", "cpu"]
    if args.keep_io_types:
        flags.append("--keep_io_types")
    if args.calibration_data is not None:
        calibration = args.calibration_data.resolve(strict=True)
        if not (calibration.is_dir() or calibration.suffix.lower() == ".npz"):
            raise ValueError("AutoCast calibration must be an NPZ file or directory of NPZ batches")
        flags.extend(["--calibration_data", str(calibration)])
    _exclusions(flags, args.nodes_to_exclude, args.op_types_to_exclude, args.calibrate_per_node)
    _convert(source, output, "modelopt.onnx.autocast", flags, args.keep_io_types, args.low_precision_type)


def quantize(source: Path, output: Path, args: ONNXModelOptQuantizerArgs) -> None:
    """Apply calibrated Q/DQ quantization; do not enable pickled or random calibration."""
    calibration = args.calibration_data_path.resolve(strict=True)
    if not calibration.is_file() or calibration.suffix not in {".npz", ".npy"}:
        raise ValueError("ModelOpt quantization requires a representative NPZ or NPY file")
    method = args.calibration_method or ("entropy" if args.quantize_mode == "int8" else "max")
    flags = ["--quantize_mode", args.quantize_mode, "--calibration_data_path", str(calibration),
             "--calibration_method", method, "--calibration_eps", "cpu",
             "--high_precision_dtype", args.high_precision_dtype]
    _exclusions(flags, args.nodes_to_exclude, args.op_types_to_exclude, args.calibrate_per_node)
    _convert(source, output, "modelopt.onnx.quantization", flags, True, args.quantize_mode)

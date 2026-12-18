"""Modern PyTorch exported-program conversion routes."""
from pathlib import Path
from typing import Any

from sinapsis_framework_converter.schemas import (
    TorchONNXConverterArgs, TorchTRTConverterArgs, TorchCoreMLConverterArgs,
    TorchLiteRTConverterArgs, TorchExecuTorchConverterArgs, TorchOpenVINOConverterArgs,
)


def load_program(source: Path) -> Any:
    """Load a trusted torch.export archive; never deserialize arbitrary .pt models."""
    import torch

    if source.suffix != '.pt2':
        raise ValueError('Expected a trusted torch.export.save .pt2 artifact')
    return torch.export.load(source)


def torch_onnx(source: Path, output: Path, args: TorchONNXConverterArgs) -> None:
    """Export the graph via torch.export, not the legacy TorchScript exporter."""
    import onnx
    import torch

    program = load_program(source)
    torch.onnx.export(program, (), str(output), dynamo=True,
                      opset_version=args.opset_version, external_data=False)
    onnx.checker.check_model(str(output))


def torch_trt(source: Path, output: Path, args: TorchTRTConverterArgs) -> None:
    """Use the Dynamo API supported by the hub's Torch-TensorRT 2.9 policy."""
    import torch_tensorrt

    program = load_program(source)
    inputs, kwargs = program.example_inputs
    if kwargs:
        raise ValueError('Torch-TensorRT route currently requires positional example inputs')
    if not inputs:
        raise ValueError('Exported program needs representative inputs')
    compiled = torch_tensorrt.dynamo.compile(
        program, inputs=inputs, workspace_size=args.workspace_size_mb * 1024**2,
        optimization_level=args.optimization_level, require_full_compilation=args.require_full_compilation,
        disable_tf32=not args.allow_tf32,
    )
    torch_tensorrt.save(compiled, str(output), output_format='exported_program', inputs=inputs)


def coreml(source: Path, output: Path, args: TorchCoreMLConverterArgs) -> None:
    """Convert an exported EDGE/ATEN program using the direct Core ML frontend."""
    import coremltools as ct

    program = load_program(source)
    if program.dialect == 'TRAINING':
        program = program.run_decompositions({})
    model = ct.convert(program, convert_to='mlprogram',
                       minimum_deployment_target=getattr(ct.target, args.deployment_target),
                       compute_precision=getattr(ct.precision, args.compute_precision.upper()))
    model.save(str(output))


def litert(source: Path, output: Path, args: TorchLiteRTConverterArgs) -> None:
    """Use the maintained LiteRT Torch frontend with the recorded sample inputs."""
    import litert_torch

    program = load_program(source)
    inputs, kwargs = program.example_inputs
    model = litert_torch.convert(program.module(), sample_args=inputs, sample_kwargs=kwargs)
    model.export(str(output))


def executorch(source: Path, output: Path, args: TorchExecuTorchConverterArgs) -> None:
    """Lower the exported program with XNNPACK delegation."""
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.exir import to_edge_transform_and_lower

    program = load_program(source)
    if args.quantization == "int8":
        from executorch.backends.xnnpack.utils.configs import get_transform_passes
        from sinapsis_framework_converter.backends.executorch_quantization import quantize_exported_program

        program = quantize_exported_program(program, args)
        edge = to_edge_transform_and_lower(
            program, partitioner=[XnnpackPartitioner()], transform_passes=get_transform_passes()
        )
    else:
        edge = to_edge_transform_and_lower(program, partitioner=[XnnpackPartitioner()])
    output.write_bytes(edge.to_executorch().buffer)


def openvino(source: Path, output: Path, args: TorchOpenVINOConverterArgs) -> None:
    """Convert the exported module to OpenVINO IR and retain both IR files."""
    import openvino as ov

    program = load_program(source)
    # Pass the exported graph directly; wrapping its GraphModule causes
    # OpenVINO to re-trace it using the obsolete TorchScript frontend.
    model = ov.convert_model(program)
    output.mkdir()
    ov.save_model(model, output / 'model.xml', compress_to_fp16=args.compress_to_fp16)

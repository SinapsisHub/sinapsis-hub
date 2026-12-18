"""ONNX graph optimization and hardware compilation; native TRT never imports Torch."""
from pathlib import Path
import sys

from sinapsis_framework_converter.helpers.tools import require_files, run_tool
from sinapsis_framework_converter.schemas import (
    ONNXTRTConverterArgs, ONNXModelOptimizerArgs, ONNXModelQuantizerArgs,
    ONNXORTConverterArgs, ONNXOpenVINOConverterArgs,
)


def tensorrt(source: Path, output: Path, args: ONNXTRTConverterArgs) -> None:
    """Build a strongly typed, explicit-shape TensorRT engine (10.13+)."""
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(source)):
        errors = '\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise ValueError(f'TensorRT ONNX parsing failed:\n{errors}')
    config = builder.create_builder_config()
    if args.allow_tf32:
        config.set_flag(trt.BuilderFlag.TF32)
    else:
        config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, args.workspace_size_mb * 1024**2)
    config.builder_optimization_level = args.optimization_level
    input_names = {network.get_input(i).name for i in range(network.num_inputs)}
    unknown = args.optimization_profiles.keys() - input_names
    if unknown:
        raise ValueError(f'Unknown TensorRT inputs: {unknown}')
    if args.optimization_profiles:
        profile = builder.create_optimization_profile()
    for index in range(network.num_inputs):
        tensor = network.get_input(index)
        if tensor.is_shape_tensor:
            raise ValueError('Shape-tensor value profiles are not supported by this route')
        shape = tuple(tensor.shape)
        spec = args.optimization_profiles.get(tensor.name)
        if -1 in shape and spec is None:
            raise ValueError(f'Dynamic input {tensor.name} requires an optimization profile')
        if spec is not None:
            if len(shape) != len(spec.min) or any(
                dim != -1 and (dim != low or dim != mid or dim != high)
                for dim, low, mid, high in zip(shape, spec.min, spec.opt, spec.max, strict=True)
            ):
                raise ValueError(f'Profile does not match network dimensions for {tensor.name}')
            if not profile.set_shape(tensor.name, spec.min, spec.opt, spec.max):
                raise ValueError(f'TensorRT rejected optimization profile for {tensor.name}')
    if args.optimization_profiles and config.add_optimization_profile(profile) < 0:
        raise ValueError('TensorRT rejected the optimization profile')
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError('TensorRT failed to build an engine')
    # Deserialize to check the engine on the current device without a Torch runtime.
    runtime = trt.Runtime(logger)
    if runtime.deserialize_cuda_engine(engine) is None:
        raise RuntimeError('TensorRT could not load the serialized engine')
    output.write_bytes(bytes(engine))


def optimize(source: Path, output: Path, args: ONNXModelOptimizerArgs) -> None:
    """Optimize ONNX for CPU using ONNX Runtime's session options."""
    import onnx
    import onnxruntime as ort

    levels = {'basic': ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
              'extended': ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
              'all': ort.GraphOptimizationLevel.ORT_ENABLE_ALL}
    options = ort.SessionOptions()
    options.graph_optimization_level = levels[args.level]
    options.optimized_model_filepath = str(output)
    ort.InferenceSession(str(source), sess_options=options, providers=['CPUExecutionProvider'])
    onnx.checker.check_model(str(output))


def quantize(source: Path, output: Path, args: ONNXModelQuantizerArgs) -> None:
    """Quantize weights with ONNX Runtime's maintained API."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(source), str(output), weight_type=getattr(QuantType, args.weight_type),
                     per_channel=args.per_channel, use_external_data_format=False)
    onnx.checker.check_model(str(output))


def ort(source: Path, output: Path, args: ONNXORTConverterArgs) -> None:
    """Run upstream ORT conversion, retaining the operator configuration."""
    output.mkdir()
    run_tool([sys.executable, '-m', 'onnxruntime.tools.convert_onnx_models_to_ort', str(source),
              '--output_dir', str(output), '--optimization_style', args.optimization_style])
    require_files(output, '*.ort')
    require_files(output, '*.config')


def openvino(source: Path, output: Path, args: ONNXOpenVINOConverterArgs) -> None:
    """Convert ONNX to OpenVINO IR."""
    import openvino as ov

    model = ov.convert_model(str(source))
    output.mkdir()
    ov.save_model(model, output / 'model.xml', compress_to_fp16=args.compress_to_fp16)
    require_files(output, '*.xml')
    require_files(output, '*.bin')

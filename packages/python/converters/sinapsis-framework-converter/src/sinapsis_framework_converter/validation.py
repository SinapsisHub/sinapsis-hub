"""Optional artifact validation, numerical comparison and small explicit benchmarks.

These are preparation-time utilities, not a production inference runtime. They never
import Torch, CuPy or PyCUDA for native TensorRT execution.
"""
from pathlib import Path
from time import perf_counter
from typing import Any


def _inputs(path: Path) -> dict[str, Any]:
    import numpy as np

    with np.load(path, allow_pickle=False) as archive:
        return {name: np.ascontiguousarray(archive[name]) for name in archive.files}


def _measure(run: Any, warmup: int, repeats: int) -> tuple[Any, list[float]]:
    if warmup < 0 or repeats < 1:
        raise ValueError('warmup must be nonnegative and repeats must be positive')
    for _ in range(warmup):
        run()
    times = []
    for _ in range(repeats):
        start = perf_counter()
        result = run()
        times.append((perf_counter() - start) * 1000)
    return result, times


def _onnx_run(model: Path, inputs: dict[str, Any], warmup: int, repeats: int) -> tuple[dict[str, Any], list[float]]:
    import onnxruntime as ort

    session = ort.InferenceSession(str(model), providers=['CPUExecutionProvider'])
    names = [item.name for item in session.get_outputs()]
    values, times = _measure(lambda: session.run(names, inputs), warmup, repeats)
    return dict(zip(names, values, strict=True)), times


def _trt_run(model: Path, inputs: dict[str, Any], warmup: int, repeats: int) -> tuple[dict[str, Any], list[float]]:
    """Reuse the independent native production runtime; timings include host transfers."""
    from sinapsis_tensorrt.runtime import ModelRuntime

    with ModelRuntime(model) as runtime:
        return _measure(lambda: runtime.run(inputs), warmup, repeats)


def benchmark(model: Path, input_file: Path, warmup: int = 3, repeats: int = 10) -> dict[str, Any]:
    """Benchmark synchronous inference with fixed named inputs; setup excluded, host transfers included."""
    import statistics

    runner = {'.onnx': _onnx_run, '.ort': _onnx_run, '.engine': _trt_run}.get(model.suffix)
    if runner is None:
        raise ValueError('Benchmark supports .onnx, .ort and native .engine files only')
    _, times = runner(model, _inputs(input_file), warmup, repeats)
    return {'model': str(model), 'repeats': repeats, 'mean_ms': statistics.mean(times),
            'median_ms': statistics.median(times), 'min_ms': min(times), 'max_ms': max(times),
            'timing': 'synchronous execution; model load excluded, host transfers included'}


def validate(model: Path, input_file: Path | None = None, reference: Path | None = None,
             atol: float = 1e-4, rtol: float = 1e-3) -> dict[str, Any]:
    """Validate graph/engine loading or compare named output tensors to a trusted NPZ reference."""
    if reference is not None and input_file is None:
        raise ValueError('Reference outputs require input data')
    if atol < 0 or rtol < 0:
        raise ValueError('Tolerances must be nonnegative')
    if input_file is not None:
        runner = {'.onnx': _onnx_run, '.ort': _onnx_run, '.engine': _trt_run}.get(model.suffix)
        if runner is None:
            raise ValueError('Execution validation supports .onnx, .ort and .engine only')
        outputs, _ = runner(model, _inputs(input_file), 0, 1)
        if reference is not None:
            import numpy as np

            expected = _inputs(reference)
            if outputs.keys() != expected.keys():
                raise ValueError('Output names differ from reference')
            for name, value in outputs.items():
                if value.shape != expected[name].shape:
                    raise ValueError(f'Output shape differs: {name}')
                np.testing.assert_allclose(value, expected[name], atol=atol, rtol=rtol, equal_nan=False)
        return {'model': str(model), 'validated': 'numerical comparison' if reference else 'execution',
                'outputs': {name: list(value.shape) for name, value in outputs.items()}}
    if model.suffix == '.onnx':
        import onnx

        onnx.checker.check_model(str(model))
    elif model.suffix == '.ort':
        import onnxruntime as ort

        ort.InferenceSession(str(model), providers=['CPUExecutionProvider'])
    elif model.suffix == '.engine':
        import tensorrt as trt

        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        if runtime.deserialize_cuda_engine(model.read_bytes()) is None:
            raise ValueError('TensorRT could not deserialize the engine')
    elif model.suffix == '.gguf':
        with model.open('rb') as stream:
            if stream.read(4) != b'GGUF':
                raise ValueError('Invalid GGUF header')
        return {'model': str(model), 'validated': 'GGUF magic only; no runtime execution'}
    else:
        raise ValueError('No standalone validator for this artifact type; use target SDK tests')
    return {'model': str(model), 'validated': 'graph/engine load check; no inference'}

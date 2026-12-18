"""Explicit calibration of exported models for the XNNPACK INT8 backend."""
from pathlib import Path
from typing import Any

import numpy as np

from sinapsis_framework_converter.schemas.mobile import TorchExecuTorchConverterArgs


def calibration_batches(
    data_path: Path, keys: list[str], examples: tuple[Any, ...]
) -> list[tuple[np.ndarray, ...]]:
    """Validate named NPZ arrays against exact positional example tensor shapes/dtypes."""
    with np.load(data_path, allow_pickle=False) as archive:
        if set(archive.files) != set(keys) or len(keys) != len(examples):
            raise ValueError(f"Expected calibration entries {keys}")
        arrays = tuple(np.ascontiguousarray(archive[k]) for k in keys)
    if not examples or any(t.ndim == 0 for t in examples):
        raise ValueError("Calibration requires batched positional tensor inputs")
    count = None
    for key, array, example in zip(keys, arrays, examples, strict=True):
        expected = example.detach().cpu().numpy()
        batch = expected.shape[0]
        if not batch or array.ndim != expected.ndim or array.shape[1:] != expected.shape[1:] or array.dtype != expected.dtype:
            raise ValueError(f"Calibration shape/dtype mismatch for {key}")
        if array.ndim != expected.ndim or array.shape[0] == 0 or array.shape[0] % batch:
            raise ValueError(f"Calibration must contain complete nonempty batches for {key}")
        if not np.isfinite(array).all():
            raise ValueError(f"Nonfinite calibration inputs for {key}")
        batches = array.shape[0] // batch
        if count is not None and batches != count:
            raise ValueError("Calibration tensors must contain the same number of batches")
        count = batches
    return [tuple(a[i * t.shape[0]:(i + 1) * t.shape[0]] for a, t in zip(arrays, examples, strict=True))
            for i in range(count or 0)]


def quantize_exported_program(program: Any, args: TorchExecuTorchConverterArgs) -> Any:
    """Run maintained PT2E static per-channel INT8 quantization before lowering."""
    import torch
    from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import XNNPACKQuantizer, get_symmetric_quantization_config

    try:
        from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
    except ImportError as exc:
        raise RuntimeError("Install sinapsis-framework-converter[executorch-quantization] for INT8") from exc

    inputs, kwargs = program.example_inputs
    if kwargs or not inputs or any(not isinstance(t, torch.Tensor) or t.device.type != "cpu" for t in inputs):
        raise ValueError("XNNPACK INT8 requires recorded positional CPU tensor inputs")
    if args.calibration_data is None:
        raise ValueError("INT8 requires explicit representative calibration data")
    keys = args.calibration_keys or list(program.graph_signature.user_inputs)
    batches = calibration_batches(args.calibration_data, keys, inputs)
    quantizer = XNNPACKQuantizer()
    quantizer.set_global(get_symmetric_quantization_config(is_per_channel=True))
    prepared = prepare_pt2e(program.module(), quantizer)
    with torch.no_grad():
        for batch in batches:
            prepared(*(torch.from_numpy(a) for a in batch))
    quantized = convert_pt2e(prepared)
    exported = torch.export.export(quantized, inputs)
    if not any("quantized_decomposed" in str(node.target) for node in exported.graph.nodes):
        raise RuntimeError("INT8 calibration did not yield quantized operators")
    return exported

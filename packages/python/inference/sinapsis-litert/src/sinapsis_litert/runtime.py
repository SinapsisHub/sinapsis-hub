from pathlib import Path
from math import prod
import numpy as np


class ModelRuntime:
    """Persistent named-signature LiteRT model with model-shaped reusable I/O buffers."""

    def __init__(self, model_path: Path, signature: str, accelerator: str, output_shapes: dict[str, list[int]], output_dtypes: dict[str, str]) -> None:
        from ai_edge_litert.compiled_model import CompiledModel, HardwareAccelerator

        self.model = CompiledModel.from_file(str(model_path), getattr(HardwareAccelerator, accelerator))
        self.signature = signature
        signatures = self.model.get_signature_list()
        if signature not in signatures:
            raise ValueError(f"Unknown signature {signature}")
        spec = signatures[signature]
        self.inputs = set(spec["inputs"])
        if set(spec["outputs"]) != set(output_shapes) or set(output_shapes) != set(output_dtypes):
            raise ValueError("Supply shape and dtype for every output tensor")
        if any(not shape or any(d <= 0 for d in shape) for shape in output_shapes.values()):
            raise ValueError("Only positive static output shapes are supported")
        self.shapes = output_shapes
        self.dtypes = {name: np.dtype(dtype) for name, dtype in output_dtypes.items()}
        if any(dt not in (np.dtype("float32"), np.dtype("int32"), np.dtype("int8")) for dt in self.dtypes.values()):
            raise ValueError("Unsupported LiteRT output dtype")
        # Compile/allocate once with the actual model tensor layouts. Generic
        # host-memory buffers can lose rank metadata and trigger an invalid
        # auto-resize of an otherwise static input tensor.
        self.input_buffers = {name: self.model.create_input_buffer_by_name(signature, name) for name in self.inputs}
        get_input_details = getattr(self.model, "get_input_tensor_details", None)
        details = (
            get_input_details(signature) if callable(get_input_details) else
            {name: buffer.get_tensor_details() for name, buffer in self.input_buffers.items()}
        )
        self.input_specs = {
            name: (tuple(details[name]["shape"]), np.dtype(details[name]["dtype"])) for name in self.inputs
        }
        self.buffers = {name: self.model.create_output_buffer_by_name(signature, name) for name in self.shapes}

    def run(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Populate the compiled input buffers without resizing or casting tensors."""
        if self.model is None:
            raise RuntimeError("Model closed")
        if inputs.keys() != self.inputs:
            raise ValueError(f"Expected inputs {self.inputs}")
        arrays = {k: np.ascontiguousarray(v) for k, v in inputs.items()}
        # Validate the whole input set before writing, including shape (not just
        # the element count), because buffer.write() copies linear host memory.
        for name, array in arrays.items():
            shape, dtype = self.input_specs[name]
            if array.dtype not in (np.dtype("float32"), np.dtype("int32"), np.dtype("int8")):
                raise ValueError(f"Unsupported LiteRT input dtype: {name}: {array.dtype}")
            if array.shape != shape or array.dtype != dtype:
                raise ValueError(
                    f"Invalid LiteRT input {name}: expected {shape} {dtype}, got {array.shape} {array.dtype}"
                )
        for name, array in arrays.items():
            self.input_buffers[name].write(array)
        self.model.run_by_name(self.signature, self.input_buffers, self.buffers)
        return {name: np.array(buf.read(prod(self.shapes[name]), self.dtypes[name].type), copy=True).reshape(self.shapes[name])
                for name, buf in self.buffers.items()}

    def close(self) -> None:
        self.input_buffers.clear()
        self.buffers.clear()
        self.model = None

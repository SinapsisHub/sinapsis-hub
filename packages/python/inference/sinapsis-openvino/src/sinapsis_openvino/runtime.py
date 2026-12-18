from pathlib import Path
import numpy as np


class ModelRuntime:
    """Retain one compiled model and inference request."""

    def __init__(self, model_path: Path, device: str = "CPU") -> None:
        import openvino as ov

        self.core = ov.Core()
        self.compiled = self.core.compile_model(str(model_path), device)
        self.request = self.compiled.create_infer_request()
        self.inputs = {p.get_any_name() for p in self.compiled.inputs}
        self.outputs = list(self.compiled.outputs)

    def run(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self.request is None:
            raise RuntimeError("Model closed")
        if inputs.keys() != self.inputs:
            raise ValueError(f"Expected {self.inputs}")
        result = self.request.infer(inputs, share_inputs=False, share_outputs=False)
        return {port.get_any_name(): result[port] for port in self.outputs}

    def close(self) -> None:
        self.request = self.compiled = self.core = None

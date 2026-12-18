from pathlib import Path
import numpy as np


class ModelRuntime:
    """Retain ExecuTorch program/method; explicit positional name mapping."""

    def __init__(self, model_path: Path, method: str, input_names: list[str], output_names: list[str]) -> None:
        from executorch.runtime import Runtime

        if len(set(input_names)) != len(input_names) or len(set(output_names)) != len(output_names):
            raise ValueError("Names must be unique")
        self.program = Runtime.get().load_program(str(model_path))
        self.method = self.program.load_method(method)
        self.inputs, self.outputs = input_names, output_names

    def run(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        import torch

        if self.method is None:
            raise RuntimeError("Program closed")
        if set(inputs) != set(self.inputs):
            raise ValueError(f"Expected {self.inputs}")
        values = self.method.execute([torch.from_numpy(np.ascontiguousarray(inputs[name])) for name in self.inputs])
        return {name: value.detach().cpu().numpy().copy() for name, value in zip(self.outputs, values, strict=True)}

    def close(self) -> None:
        self.method = self.program = None

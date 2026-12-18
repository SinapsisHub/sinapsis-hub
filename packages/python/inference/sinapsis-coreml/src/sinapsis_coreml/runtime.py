from pathlib import Path
import sys
import numpy as np


class ModelRuntime:
    """Load a Core ML model once, then predict on named arrays."""

    def __init__(self, model_path: Path, compute_units: str = "ALL") -> None:
        if sys.platform != "darwin":
            raise RuntimeError("Core ML prediction requires macOS")
        import coremltools as ct

        units = getattr(ct.ComputeUnit, compute_units)
        if model_path.suffix == ".mlmodelc":
            self.model = ct.models.CompiledMLModel(str(model_path), compute_units=units)
        else:
            self.model = ct.models.MLModel(str(model_path), compute_units=units)

    def run(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self.model is None:
            raise RuntimeError("Model closed")
        outputs = self.model.predict(inputs)
        if not all(isinstance(value, np.ndarray) for value in outputs.values()):
            raise TypeError("Only numeric multiarray outputs are supported; classifier dictionaries and image outputs require separate adapters")
        return outputs

    def close(self) -> None:
        self.model = None

"""Execute trusted Torch-TensorRT exported programs using the optional Torch runtime."""

from pathlib import Path
from typing import Any

import numpy as np
from pydantic import Field
from sinapsis.template import OutputTypes, UIPropertiesMetadata
from sinapsis_inference_base.base import GraphInferenceBase, InferenceAttributes


class TorchTensorRTAttributes(InferenceAttributes):
    """Explicit positional input/output names for a compiled exported program."""

    input_names: list[str] = Field(min_length=1)
    output_names: list[str] = Field(min_length=1)
    device_id: int = Field(default=0, ge=0)
    offload_to_numpy: bool = True


class TorchTensorRTRuntime:
    """Keep compiled weights and TensorRT context loaded until shutdown."""

    def __init__(self, attributes: TorchTensorRTAttributes) -> None:
        import torch
        import torch_tensorrt  # noqa: F401 - register serialized TensorRT operators

        self.attributes = attributes
        path = Path(attributes.model_path).resolve(strict=True)
        if path.suffix != ".pt2":
            raise ValueError("Torch-TensorRT inference requires a trusted exported program (.pt2)")
        if len(set(attributes.input_names)) != len(attributes.input_names) or len(set(attributes.output_names)) != len(attributes.output_names):
            raise ValueError("Duplicate tensor names")
        self.device = torch.device("cuda", attributes.device_id)
        with torch.cuda.device(self.device):
            self.module = torch.export.load(path).module()

    def run(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Bind positional numeric packets and return ordered tensor results."""
        import torch

        attrs = self.attributes
        if set(inputs) != set(attrs.input_names):
            raise ValueError("Input names must match the compiled program")
        with torch.cuda.device(self.device), torch.inference_mode():
            args = []
            for name in attrs.input_names:
                value = inputs[name]
                if not isinstance(value, (np.ndarray, torch.Tensor)):
                    raise TypeError("Use an explicit DLPack conversion template for other array types")
                args.append(torch.as_tensor(value, device=self.device))
            values = self.module(*args)
            if isinstance(values, torch.Tensor):
                values = (values,)
            if not isinstance(values, (list, tuple)) or len(values) != len(attrs.output_names):
                raise ValueError("Output names must match the compiled program")
            if not all(isinstance(value, torch.Tensor) for value in values):
                raise TypeError("Expected tensor outputs")
            return {name: value.detach().cpu().numpy() if attrs.offload_to_numpy else value.detach()
                    for name, value in zip(attrs.output_names, values, strict=True)}

    def close(self) -> None:
        """Release the loaded exported program."""
        self.module = None


class TorchTensorRTInference(GraphInferenceBase):
    """Run compiled .pt2 programs on explicitly bound semantic packets."""

    AttributesBaseModel = TorchTensorRTAttributes
    attributes: TorchTensorRTAttributes
    UIProperties = UIPropertiesMetadata(category="Inference", output_type=OutputTypes.MULTIMODAL,
                                        tags=["TensorRT", "Torch"])

    def load_runtime(self) -> TorchTensorRTRuntime:
        """Load the compiled program once."""
        return TorchTensorRTRuntime(self.attributes)

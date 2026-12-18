from pathlib import Path
import numpy as np


class ModelRuntime:
    """Persistent ONNX Runtime session with explicit provider selection."""

    def __init__(self, model_path: Path, provider: str = "CPUExecutionProvider", device_id: int = 0) -> None:
        import onnxruntime as ort

        if provider not in ort.get_available_providers():
            raise RuntimeError(f"Requested provider {provider} unavailable")
        options = ort.SessionOptions()
        if provider != "CPUExecutionProvider":
            options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        self.session = ort.InferenceSession(str(model_path), sess_options=options,
            providers=[provider], provider_options=[{"device_id": str(device_id)} if provider != "CPUExecutionProvider" else {}])
        self.session.disable_fallback()
        if provider not in self.session.get_providers():
            raise RuntimeError(f"Requested provider {provider} was not loaded")
        self.inputs = {item.name for item in self.session.get_inputs()}
        self.outputs = [item.name for item in self.session.get_outputs()]

    def run(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if self.session is None:
            raise RuntimeError("Session closed")
        if inputs.keys() != self.inputs:
            raise ValueError(f"Expected inputs {self.inputs}; got {set(inputs)}")
        return dict(zip(self.outputs, self.session.run(self.outputs, inputs), strict=True))

    def close(self) -> None:
        self.session = None

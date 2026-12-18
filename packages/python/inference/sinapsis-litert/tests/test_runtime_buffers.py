"""Regression tests for model-shaped LiteRT input buffers without a native SDK."""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from sinapsis_litert.runtime import ModelRuntime


class Buffer:
    """Model-owned mock tensor buffer with a fixed layout."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.value = np.zeros(shape, dtype=np.float32)
        self.writes = 0

    def get_tensor_details(self) -> dict:
        """Expose the allocated tensor shape and dtype."""
        return {"shape": list(self.value.shape), "dtype": self.value.dtype}

    def write(self, array: np.ndarray) -> None:
        """Copy into the existing native tensor."""
        self.writes += 1
        self.value[:] = array

    def read(self, count: int, dtype: type) -> np.ndarray:
        """Return a view deliberately to check output ownership."""
        return self.value.reshape(-1)[:count].astype(dtype, copy=False)


class CompiledModel:
    """Mock the model-defined buffers and named-signature invocation."""

    def __init__(self) -> None:
        self.inputs = {"args_0": Buffer((1, 3, 4, 4))}
        self.outputs = {"output_0": Buffer((1, 2))}
        self.input_creations = 0
        self.output_creations = 0
        self.calls = 0

    def get_signature_list(self) -> dict:
        """Return the model signature, not generic host-array names."""
        return {"serving_default": {"inputs": ["args_0"], "outputs": ["output_0"]}}

    def create_input_buffer_by_name(self, signature: str, name: str) -> Buffer:
        """Allocate a tensor with the model's static NCHW dimensions."""
        assert signature == "serving_default"
        self.input_creations += 1
        return self.inputs[name]

    def create_output_buffer_by_name(self, signature: str, name: str) -> Buffer:
        """Allocate the persistent output tensor."""
        assert signature == "serving_default"
        self.output_creations += 1
        return self.outputs[name]

    def run_by_name(self, signature: str, inputs: dict, outputs: dict) -> None:
        """Require the exact model-allocated buffers."""
        assert signature == "serving_default"
        assert inputs == self.inputs and outputs == self.outputs
        self.calls += 1
        self.outputs["output_0"].value[:] = self.inputs["args_0"].value.mean()


class TestModelBuffers(TestCase):
    """Verify static input layouts, buffer reuse, and independent output arrays."""

    def make_runtime(self, model: CompiledModel) -> ModelRuntime:
        """Install the fake native module only while the runtime is initialized."""
        sdk = ModuleType("ai_edge_litert")
        compiled = ModuleType("ai_edge_litert.compiled_model")
        compiled.CompiledModel = SimpleNamespace(from_file=lambda *_: model)
        compiled.HardwareAccelerator = SimpleNamespace(CPU=0)
        with patch.dict(sys.modules, {"ai_edge_litert": sdk, "ai_edge_litert.compiled_model": compiled}):
            return ModelRuntime(
                Path("unused.tflite"), "serving_default", "CPU", {"output_0": [1, 2]}, {"output_0": "float32"}
            )

    def test_reuse_model_buffers_and_copy_outputs(self) -> None:
        """Do not wrap inputs as flat, per-inference host buffers."""
        model = CompiledModel()
        runtime = self.make_runtime(model)
        try:
            first = runtime.run({"args_0": np.ones((1, 3, 4, 4), dtype=np.float32)})["output_0"]
            second = runtime.run({"args_0": np.full((1, 3, 4, 4), 2, dtype=np.float32)})["output_0"]
            self.assertEqual(model.input_creations, 1)
            self.assertEqual(model.output_creations, 1)
            self.assertEqual(model.calls, 2)
            np.testing.assert_array_equal(first, 1)
            np.testing.assert_array_equal(second, 2)
        finally:
            runtime.close()
        runtime.close()
        self.assertFalse(runtime.input_buffers)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            runtime.run({})

    def test_wrong_shape_or_dtype_rejected_before_write(self) -> None:
        """Reject equal-element-count wrong layouts instead of silently flattening."""
        model = CompiledModel()
        runtime = self.make_runtime(model)
        try:
            for wrong in (
                np.ones((1, 4, 4, 3), dtype=np.float32),
                np.ones((1, 3, 4, 4), dtype=np.int32),
            ):
                with self.assertRaisesRegex(ValueError, "Invalid LiteRT input args_0"):
                    runtime.run({"args_0": wrong})
            self.assertEqual(model.inputs["args_0"].writes, 0)
            self.assertEqual(model.calls, 0)
        finally:
            runtime.close()

    def test_signature_input_metadata(self) -> None:
        """Also support SDKs exposing input metadata at the compiled model level."""
        model = CompiledModel()
        model.get_input_tensor_details = lambda _: {
            name: buffer.get_tensor_details() for name, buffer in model.inputs.items()
        }
        runtime = self.make_runtime(model)
        try:
            self.assertEqual(runtime.input_specs["args_0"], ((1, 3, 4, 4), np.dtype("float32")))
        finally:
            runtime.close()

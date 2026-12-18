import sys
from types import SimpleNamespace
import numpy as np
import pytest
from sinapsis_onnxruntime.runtime import ModelRuntime


def test_session_reuse(monkeypatch, tmp_path):
    calls = []
    class Session:
        def __init__(self, path, **kwargs): calls.append("load")
        def disable_fallback(self): calls.append("disable_fallback")
        def get_providers(self): return ["CPUExecutionProvider"]
        def get_inputs(self): return [SimpleNamespace(name="x")]
        def get_outputs(self): return [SimpleNamespace(name="y")]
        def run(self, names, inputs): calls.append("run"); return [inputs["x"] + 1]
    monkeypatch.setitem(sys.modules,"onnxruntime",SimpleNamespace(SessionOptions=object, InferenceSession=Session,
        get_available_providers=lambda: ["CPUExecutionProvider"]))
    rt = ModelRuntime(tmp_path / "model.onnx")
    np.testing.assert_array_equal(rt.run({"x":np.array([1])})["y"],[2])
    np.testing.assert_array_equal(rt.run({"x":np.array([2])})["y"],[3])
    assert calls == ["load", "disable_fallback", "run", "run"]
    with pytest.raises(ValueError): rt.run({"wrong":np.array([1])})
    rt.close()
    with pytest.raises(RuntimeError): rt.run({"x":np.array([1])})
    with pytest.raises(RuntimeError): ModelRuntime(tmp_path / "model.onnx", "CUDAExecutionProvider")

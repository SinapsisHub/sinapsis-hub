import sys
from types import SimpleNamespace
from pathlib import Path

import pytest
from sinapsis_framework_converter.backends.apple import _save_coreai


def test_coreai_decomposition_and_save(monkeypatch,tmp_path):
    calls = []
    class Program:
        def run_decompositions(self, table):
            calls.append(("decompose", table)); return self
    class Converter:
        def add_exported_program(self, ep, **kwargs):
            calls.append(("export", ep, kwargs)); return self
        def to_coreai(self): return self
        def save_asset(self,path): calls.append(("save",path)); path.mkdir(); (path/"model").write_text("fixture")
    monkeypatch.setitem(sys.modules,"coreai_torch",SimpleNamespace(TorchConverter=Converter,get_decomp_table=lambda:"table"))
    ep=Program(); target=tmp_path/"model.aimodel"
    _save_coreai(ep,target,["x"],["y"])
    assert calls == [("decompose","table"),("export",ep,{"input_names":["x"],"output_names":["y"]}),("save",target)]
    with pytest.raises(ValueError): _save_coreai(ep,target,["x","x"],["y"])



def test_hf_coreml_traces_with_explicit_named_inputs(monkeypatch, tmp_path):
    """HF Core ML uses the stable frontend and passes named int32 inputs."""
    import numpy as np
    from contextlib import nullcontext
    from sinapsis_framework_converter.backends import apple
    from sinapsis_framework_converter.schemas.apple import HuggingFaceCoreMLConverterArgs

    class Sample:
        def __init__(self, value):
            self.value = value
            self.shape = value.shape
            self.dtype = value.dtype.type

        def numpy(self):
            return self.value

    samples = (Sample(np.ones((1, 4), dtype=np.int32)), Sample(np.ones((1, 4), dtype=np.int32)))
    model = object()
    traced = object()
    calls = {}

    def load(*args, **kwargs):
        assert kwargs == {"eager_attention": True}
        return model, samples, ["input_ids", "attention_mask"], "logits"

    def trace(actual_model, inputs):
        assert actual_model is model and inputs == samples
        return traced

    def convert(graph, **kwargs):
        assert graph is traced
        calls.update(kwargs)
        return SimpleNamespace(save=lambda path: calls.update(path=path))

    monkeypatch.setattr(apple, "_hf_module", load)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        int64=np.int64, no_grad=nullcontext, jit=SimpleNamespace(trace=trace)
    ))
    monkeypatch.setitem(sys.modules, "coremltools", SimpleNamespace(
        TensorType=lambda **kwargs: kwargs, convert=convert,
        target=SimpleNamespace(iOS18="iOS18"), precision=SimpleNamespace(FLOAT32="float32")
    ))
    output = tmp_path / "model.mlpackage"
    args = HuggingFaceCoreMLConverterArgs(
        task="text-classification", sample_inputs=tmp_path / "inputs.npz", compute_precision="float32"
    )
    apple.hf_coreml(tmp_path, output, args)
    assert calls["inputs"] == [
        {"name": "input_ids", "shape": (1, 4), "dtype": np.int32},
        {"name": "attention_mask", "shape": (1, 4), "dtype": np.int32},
    ]
    assert calls["outputs"] == [{"name": "logits"}]
    assert calls["compute_precision"] == "float32"
    assert calls["path"] == str(output)

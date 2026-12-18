"""Test integration boundaries without installing heavyweight SDKs or downloading models."""
import json
import sys
from types import SimpleNamespace

import pytest

from sinapsis_framework_converter.backends import llm, llm_compression
from sinapsis_framework_converter.schemas import HuggingFaceGGUFConverterArgs, HuggingFaceModelQuantizerArgs


def checkpoint(path, compressed=False):
    path.mkdir(exist_ok=True)
    (path / "config.json").write_text(json.dumps({"quantization_config": {"format": "pack-quantized"}} if compressed else {}))
    (path / "model.safetensors").write_bytes(b"fixture")
    (path / "tokenizer_config.json").write_text("{}")


def test_llm_compressor_oneshot_boundary(tmp_path, monkeypatch):
    source, output = tmp_path / "source", tmp_path / "output"
    checkpoint(source)
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("quantization_stage: {}")
    data = tmp_path / "calibration.jsonl"
    data.write_text('{"text":"test"}\n')
    calls = {}
    model, tokenizer = object(), object()

    def load_model(path, **kwargs):
        calls["load"] = (path, kwargs)
        return model

    def oneshot(**kwargs):
        calls["oneshot"] = kwargs
        checkpoint(output, compressed=True)

    dataset = SimpleNamespace(column_names=["text"])
    monkeypatch.setitem(sys.modules, "llmcompressor", SimpleNamespace(oneshot=oneshot))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=load_model),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: tokenizer),
    ))
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *args, **kwargs: dataset))
    llm_compression.compress(source, output, HuggingFaceModelQuantizerArgs(recipe_path=recipe, calibration_dataset=data))
    assert calls["load"][1]["use_safetensors"] is True
    assert calls["load"][1]["trust_remote_code"] is False
    assert calls["oneshot"]["model"] is model
    assert calls["oneshot"]["tokenizer"] is tokenizer
    assert calls["oneshot"]["dataset"] is dataset
    assert calls["oneshot"]["recipe"] == str(recipe)
    assert calls["oneshot"]["output_dir"] == str(output)


def test_gguf_subprocess_uses_active_python_and_checks_header(tmp_path):
    source, output = tmp_path / "source", tmp_path / "output.gguf"
    checkpoint(source)
    script = tmp_path / "convert.py"
    script.write_text("import sys\nfrom pathlib import Path\nPath(sys.argv[sys.argv.index('--outfile')+1]).write_bytes(b'GGUFtest')\n")
    args = HuggingFaceGGUFConverterArgs(conversion_script=script)
    llm.gguf(source, output, args)
    assert output.read_bytes() == b"GGUFtest"
    script.write_text(script.read_text().replace("GGUFtest", "BAD!"))
    with pytest.raises(ValueError, match="Not a GGUF"):
        llm.gguf(source, output, args)

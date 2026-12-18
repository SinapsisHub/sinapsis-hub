"""Regression checks for native export routing and isolated tool selection."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from sinapsis_framework_converter.backends import llm, pytorch
from sinapsis_framework_converter.schemas import HuggingFaceLiteRTConverterArgs, TorchOpenVINOConverterArgs


def test_openvino_receives_exported_program(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Do not unwrap and re-trace an already-exported graph."""
    program = object()
    observed = []
    monkeypatch.setattr(pytorch, "load_program", lambda _: program)
    monkeypatch.setitem(sys.modules, "openvino", SimpleNamespace(
        convert_model=lambda model: observed.append(model) or model,
        save_model=lambda model, path, **kwargs: observed.append((model, path, kwargs)),
    ))
    target = tmp_path / "ir"
    pytorch.openvino(tmp_path / "model.pt2", target, TorchOpenVINOConverterArgs(compress_to_fp16=False))
    assert observed == [program, (program, target / "model.xml", {"compress_to_fp16": False})]


def test_external_litert_tool(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An explicit native CLI avoids importing LiteRT Torch into the agent."""
    tool = tmp_path / "bin" / "litert-torch"
    tool.parent.mkdir()
    tool.touch()
    args = HuggingFaceLiteRTConverterArgs(litert_executable=tool)
    observed = []
    monkeypatch.setattr(llm, "_checkpoint", lambda _: None)
    monkeypatch.setattr(llm, "require_files", lambda *_: None)
    monkeypatch.setattr(llm, "run_tool", lambda command: observed.append(command))
    llm.hf_litert(tmp_path / "source", tmp_path / "bundle", args)
    assert observed[0][0] == str(tool)
    assert tool in args.dependencies()

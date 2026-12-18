"""Regression checks for the active converter routes and typed options."""

from subprocess import CalledProcessError

import pytest
from pydantic import ValidationError

from sinapsis_framework_converter.backends import llm
from sinapsis_framework_converter.registry import ROUTES
from sinapsis_framework_converter.schemas import GGUFModelQuantizerArgs, ShapeProfile


@pytest.mark.parametrize("name", ROUTES)
def test_route_resolves_without_optional_sdk(name):
    assert callable(ROUTES[name].load())


def test_quantize_subprocess_failure(tmp_path, monkeypatch):
    source = tmp_path / "in.gguf"
    source.write_bytes(b"GGUFdata")
    output = tmp_path / "out.gguf"
    executable = tmp_path / "llama-quantize"
    executable.touch()

    def fail(command):
        assert command[:3] == [str(executable), str(source), str(output)]
        raise CalledProcessError(1, command)

    monkeypatch.setattr(llm, "run_tool", fail)
    with pytest.raises(CalledProcessError):
        llm.quantize_gguf(source, output, GGUFModelQuantizerArgs(quantize_executable=executable))
    assert not output.exists()


def test_shape_profile_validation():
    assert ShapeProfile(min=[1, 3], opt=[2, 3], max=[4, 3]).opt == [2, 3]
    with pytest.raises(ValidationError):
        ShapeProfile(min=[2], opt=[1], max=[4])

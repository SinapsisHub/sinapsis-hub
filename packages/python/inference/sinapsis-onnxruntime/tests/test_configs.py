"""Validate installed configs with the canonical framework, not a local schema."""
from importlib.resources import files

import pytest
import yaml


@pytest.mark.integration
def test_agent_configs() -> None:
    pytest.importorskip("sinapsis")
    from sinapsis.agent import generic_agent_schema_builder
    from sinapsis_onnxruntime import templates

    configs = files("sinapsis_onnxruntime").joinpath("configs")
    for path in configs.iterdir():
        if path.name.endswith(".yaml"):
            data = yaml.safe_load(path.read_text())
            if any("TextGeneration" in item["class_name"] for item in data["templates"]):
                from importlib.util import find_spec

                if find_spec("sinapsis_chatbots_base") is None:
                    continue  # optional LLM extras are tested in their own environments
            for item in data["templates"][1:]:
                if item["class_name"] in templates.__all__:
                    cls = getattr(templates, item["class_name"])
                    cls.AttributesBaseModel.model_validate(item["attributes"])
            assert generic_agent_schema_builder(data) is not None

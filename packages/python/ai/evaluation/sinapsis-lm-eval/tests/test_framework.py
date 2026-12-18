"""Real framework discovery, attributes and packets (fake only costly evaluation)."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from sinapsis.agent import generic_agent_schema_builder
from sinapsis.data_transport import DataContainer, FilePacket, TextPacket
from sinapsis.template import TemplateMetadata

from sinapsis_lm_eval import templates
from sinapsis_lm_eval.reports import read_report, write_report
from sinapsis_lm_eval.templates import LMEvalComparison, LMEvalVLLM
from sinapsis_lm_eval.templates import vllm_evaluation
from test_reports import make_report

CONFIGS = sorted((Path(templates.__file__).parents[1] / "configs").glob("*.yaml"))


def metadata(name: str) -> TemplateMetadata:
    return TemplateMetadata(template_instance_name=name, agent_name="test_agent")


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_canonical_configs(path: Path) -> None:
    config = yaml.safe_load(path.read_text())
    schema = generic_agent_schema_builder(config)
    assert schema.sorted_templates[0].class_name == "InputTemplate"
    # OutputTemplate may be automatically injected by the canonical builder.
    # Validate package attributes against only the original configured nodes.
    for item in yaml.safe_load(path.read_text())["templates"]:
        if item["class_name"] in templates.__all__:
            cls = getattr(templates, item["class_name"])
            cls.AttributesBaseModel(**item["attributes"])


def test_vllm_packet_contract(tmp_path, monkeypatch) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    report_path = tmp_path / "report.json"
    calls = []

    def backend(path, settings, options):
        calls.append((path, settings, options))
        return make_report(model=str(path))

    monkeypatch.setattr(vllm_evaluation, "evaluate_vllm", backend)
    template = LMEvalVLLM({
        "metadata": metadata("Evaluate"),
        "source_file_index": 0,
        "tasks": ["arc_easy"],
        "output_path": str(report_path),
    })
    upstream = FilePacket(content=str(model))
    text = TextPacket(content="unrelated")
    container = DataContainer()
    container.files.append(upstream)
    container.texts.append(text)
    assert template.execute(container) is container
    assert container.files[0] is upstream
    assert container.texts[0] is text
    assert container.files[-1].content == str(report_path)
    assert container.files[-1].source == "Evaluate"
    assert read_report(report_path).model == str(model)
    assert len(calls) == 1
    with pytest.raises(FileExistsError):
        template.execute(container)
    assert len(calls) == 1


def test_source_and_missing_model_validation(tmp_path) -> None:
    with pytest.raises(ValidationError):
        LMEvalVLLM.AttributesBaseModel(output_path=str(tmp_path / "result.json"))
    with pytest.raises(ValidationError):
        LMEvalVLLM.AttributesBaseModel(
            output_path=str(tmp_path / "result.json"), model_path="a", source_file_index=0,
        )
    template = LMEvalVLLM({
        "metadata": metadata("Evaluate"), "source_file_index": 0,
        "output_path": str(tmp_path / "result.json"),
    })
    with pytest.raises(ValueError, match="FilePacket"):
        template.execute(DataContainer())


def test_comparison_packet_contract(tmp_path) -> None:
    a, b, output = [tmp_path / name for name in ("a.json", "b.json", "out.json")]
    write_report(make_report(model="a"), a, overwrite=False)
    write_report(make_report(model="b"), b, overwrite=False)
    container = DataContainer()
    container.files.extend([FilePacket(content=str(a)), FilePacket(content=str(b))])
    template = LMEvalComparison({
        "metadata": metadata("Compare"), "reference_file_index": 0, "candidate_file_index": 1,
        "output_path": str(output),
    })
    assert template.execute(container) is container
    assert len(container.files) == 3
    assert container.files[-1].source == "Compare"
    assert output.is_file()
    assert read_report(a).model == "a"
    assert read_report(b).model == "b"


def test_real_comparison_agent(tmp_path) -> None:
    """Exercise real Agent building, discovery, execution, and result output."""
    from sinapsis.cli import generic_agent_builder

    a, b, output = [tmp_path / name for name in ("a.json", "b.json", "out.json")]
    write_report(make_report(model="a"), a, overwrite=False)
    write_report(make_report(model="b"), b, overwrite=False)
    config = yaml.safe_load(next(p for p in CONFIGS if p.name == "qwen_compare_smoke.yaml").read_text())
    config["templates"][1]["attributes"] = {
        "reference_path": str(a), "candidate_path": str(b), "output_path": str(output),
    }
    path = tmp_path / "agent.yaml"
    path.write_text(yaml.safe_dump(config))
    agent = generic_agent_builder(path)
    agent(container=None)
    assert output.is_file()


def test_real_evaluation_agent_with_recording_backend(tmp_path, monkeypatch) -> None:
    """Exercise an evaluation Agent while replacing only expensive backend execution."""
    from sinapsis.cli import generic_agent_builder

    model = tmp_path / "checkpoint"
    model.mkdir()
    (model / "config.json").write_text("{}")
    output = tmp_path / "evaluation.json"
    calls = []

    def backend(path, settings, options):
        calls.append((path, settings, options))
        return make_report(model=str(path))

    monkeypatch.setattr(vllm_evaluation, "evaluate_vllm", backend)
    config = yaml.safe_load(next(p for p in CONFIGS if p.name == "qwen_original_smoke.yaml").read_text())
    config["templates"][1]["attributes"].update(model_path=str(model), output_path=str(output))
    path = tmp_path / "agent.yaml"
    path.write_text(yaml.safe_dump(config))
    agent = generic_agent_builder(path)
    agent(container=None)
    assert len(calls) == 1
    assert read_report(output).model == str(model)

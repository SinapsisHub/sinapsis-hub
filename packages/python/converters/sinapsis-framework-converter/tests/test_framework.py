"""Real framework discovery, canonical Agent validation and Template lifecycle.

No Sinapsis fakes. This suite must run (not skip) in the release environment.
"""
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

pytest.importorskip('sinapsis', reason='Install the real Sinapsis 1.x distribution')
from sinapsis.agent import generic_agent_schema_builder
from sinapsis.data_transport import DataContainer, FilePacket
from sinapsis.template import Template, TemplateMetadata

from sinapsis_framework_converter import templates
from sinapsis_framework_converter.schemas import ConversionArtifact
from sinapsis_framework_converter.templates import base

CONFIGS = sorted((Path(templates.__file__).parents[1] / 'configs').glob('*.yaml'))


@pytest.mark.parametrize('path', CONFIGS, ids=lambda p: p.stem)
def test_canonical_agent_and_actual_attribute_models(path):
    config = yaml.safe_load(path.read_text())
    # The canonical builder can mutate its input (e.g. append OutputTemplate).
    # Keep the authored config for package-specific attribute checks.
    schema = generic_agent_schema_builder(deepcopy(config))
    order = [t.template_name for t in schema.sorted_templates]
    assert order[0] == 'InputTemplate'
    assert 'OutputTemplate' in order
    for item in config['templates'][1:]:
        assert order.index(item['template_input']) < order.index(item['template_name'])
        cls = getattr(templates, item['class_name'])
        assert issubclass(cls, Template)
        cls.AttributesBaseModel(**item['attributes'])


def configured_converter_cases():
    """Test every authored converter occurrence, including FilePacket chains."""
    for path in CONFIGS:
        for item in yaml.safe_load(path.read_text())['templates']:
            if item['class_name'] in templates.__all__:
                yield pytest.param(item, id=f"{path.stem}-{item['template_name']}")


@pytest.mark.parametrize('item', list(configured_converter_cases()))
def test_every_template_constructs_and_publishes_without_loading_sdk(item, tmp_path, monkeypatch):
    cls = getattr(templates, item['class_name'])
    attrs = deepcopy(item['attributes'])
    source = tmp_path / 'source'
    source.write_text('input')
    output = tmp_path / 'artifact'
    output.write_text('result')
    # Preserve the source mode chosen by the actual Agent config.
    index = attrs.get('source_file_index')
    if index is None:
        attrs['model_path'] = str(source)
    else:
        assert attrs.get('model_path') is None
    attrs.update(output_path=str(output), metadata=TemplateMetadata(template_instance_name='Convert', agent_name='test'))

    def make_container():
        container = DataContainer()
        if index is not None:
            for i in range(index + 1):
                packet_path = source if i == index else tmp_path / f'other-{i}'
                container.files.append(FilePacket(content=str(packet_path), source='Producer'))
        return container

    calls = []

    def record(route, src, dest, opts, policy):
        calls.append((route, src, opts))
        assert src == source.resolve()
        assert dest == output
        return ConversionArtifact(path=output, route=route, revision='one')

    monkeypatch.setattr(base, 'ensure_converted', record)
    instance = cls(attrs)
    first = make_container()
    first.generic_data['unrelated'] = 123
    assert instance.execute(first) is first
    assert first.generic_data['unrelated'] == 123
    if index is not None:
        assert Path(first.files[index].content) == source
    assert Path(first.files[-1].content) == output
    assert first.generic_data['Convert']['path'] == str(output)
    second = make_container()
    assert instance.execute(second) is second
    assert Path(second.files[-1].content) == output
    assert second.generic_data['Convert']['revision'] == 'one'
    assert len(calls) == 1
    instance.reset_state()
    instance.execute(make_container())
    assert len(calls) == 2


def test_upstream_revision_retained_and_failed_replacement_retried(tmp_path, monkeypatch):
    source = tmp_path / 'model'; source.write_bytes(b'a')
    output = tmp_path / 'converted.onnx'; output.write_bytes(b'b')
    cls = templates.TorchONNXConverter
    instance = cls({'metadata': TemplateMetadata(template_instance_name='Convert', agent_name='test'),
                    'source_file_index': 0, 'output_path': str(output)})
    calls = []
    fail = False
    def convert(route, src, dest, opts, policy):
        calls.append(src)
        if fail: raise RuntimeError('replacement failed')
        return ConversionArtifact(path=output, route=route)
    monkeypatch.setattr(base, 'ensure_converted', convert)
    with pytest.raises(ValueError): instance.execute(DataContainer())
    first = DataContainer(files=[FilePacket(content=str(source), source='Producer')])
    instance.execute(first); instance.execute(first); assert len(calls) == 1
    source.write_bytes(b'changed'); fail = True
    with pytest.raises(RuntimeError): instance.execute(first)
    fail = False; instance.execute(first); assert len(calls) == 3

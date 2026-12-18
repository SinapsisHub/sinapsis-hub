"""Check all packaged Agent examples and their concrete route options."""
import ast
from pathlib import Path
import tomllib

import pytest
import yaml

from sinapsis_framework_converter.registry import ROUTES

ROOT = Path(__file__).parents[1]
PACKAGE = ROOT / 'src' / 'sinapsis_framework_converter'
CONFIGS = sorted((PACKAGE / 'configs').glob('*.yaml'))


def read_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding='utf-8'))


def templates_from_source() -> dict[str, str]:
    classes = {}
    for path in (PACKAGE / 'templates').rglob('*.py'):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.ClassDef):
                for statement in node.body:
                    if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name) and statement.target.id == 'route' and isinstance(statement.value, ast.Constant):
                        classes[node.name] = statement.value.value
    return classes


def test_routes_and_template_configs_cover_all_public_classes() -> None:
    mapping = templates_from_source()
    from sinapsis_framework_converter import templates

    assert len(mapping) == len(ROUTES) == 36
    assert set(mapping) == set(templates.__all__)
    assert set(mapping.values()) == set(ROUTES)
    used = {t['class_name'] for path in CONFIGS for t in read_config(path)['templates']}
    assert used - {'InputTemplate'} == set(mapping)
    assert not (ROOT / 'examples').exists()
    assert 'ModelConversion' not in templates.__all__
    metadata = tomllib.loads((ROOT / 'pyproject.toml').read_text())
    assert set(r.extra for r in ROUTES.values()) <= metadata['project']['optional-dependencies'].keys()
    assert metadata['project']['requires-python'] == '>=3.13'
    assert 'sinapsis-core' not in str(metadata['project']['dependencies'])
    assert 'all' not in metadata['project']['optional-dependencies']


@pytest.mark.parametrize('path', CONFIGS, ids=lambda p: p.stem)
def test_config_shape_and_backend_options(path: Path) -> None:
    """Static consistency only, not a substitute for the canonical Agent builder."""
    mapping = templates_from_source()
    config = read_config(path)
    assert set(config) == {'agent', 'templates'}
    seen = set()
    assert config['templates'][0]['class_name'] == 'InputTemplate'
    for template in config['templates']:
        assert template['template_name'] not in seen
        if template['class_name'] != 'InputTemplate':
            assert template['template_input'] in seen
            spec = ROUTES[mapping[template['class_name']]]
            attrs = template['attributes']
            assert bool(attrs.get('model_path')) != (attrs.get('source_file_index') is not None)
            assert attrs.get('conversion_policy') == 'if_missing'
            if spec.suffix:
                assert Path(attrs['output_path']).suffix == spec.suffix
            spec.options.model_validate(attrs.get('conversion_args', {}))
        seen.add(template['template_name'])


def test_no_legacy_imports_or_generic_template() -> None:
    for path in PACKAGE.rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or '').startswith('sinapsis_core'), path
            elif isinstance(node, ast.Import):
                assert not any(alias.name.startswith(('sinapsis_core', 'cupy', 'pycuda')) for alias in node.names), path


def test_real_model_matrix_covers_every_route():
    import json
    rows = json.loads((PACKAGE / 'testing/model_matrix.json').read_text())
    assert {row['route'] for row in rows} == set(ROUTES)
    assert len(rows) == len(ROUTES)
    for row in rows:
        config = read_config(PACKAGE / 'configs' / row['config'])
        assert config['templates'][1]['class_name'] == row['template']
        assert config['templates'][1]['attributes']['model_path'] == row['source']
        assert config['templates'][1]['attributes']['output_path'] == row['artifact']

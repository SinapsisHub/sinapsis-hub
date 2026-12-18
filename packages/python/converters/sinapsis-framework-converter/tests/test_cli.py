"""Standalone CLI must never become an Agent runner."""
import subprocess
import sys
from pathlib import Path

from typer.testing import CliRunner

from sinapsis_framework_converter.cli import app
from sinapsis_framework_converter.registry import Route

runner = CliRunner()


def test_commands_and_typed_options():
    result = runner.invoke(app, ['--help'])
    assert result.exit_code == 0
    assert 'benchmark' in result.stdout and 'validate' in result.stdout
    assert runner.invoke(app, ['run', '--help']).exit_code != 0
    result = runner.invoke(app, ['formats', '--route', 'hf-compressed'])
    assert result.exit_code == 0 and 'recipe_path' in result.stdout
    result = runner.invoke(app, ['convert', '--help'])
    assert '--config' not in result.stdout


def test_cli_delegates_to_same_conversion_service(tmp_path, monkeypatch):
    src, out = tmp_path / 'a.pt2', tmp_path / 'a.onnx'
    src.write_bytes(b'a')
    def backend(source, output, opts):
        assert opts.opset_version == 19
        output.write_bytes(b'onnx')
    monkeypatch.setattr(Route, 'load', lambda self: backend)
    result = runner.invoke(app, ['convert', '--route', 'torch-onnx', '--source', str(src), '--output', str(out), '--option', 'opset_version=19'])
    assert result.exit_code == 0, result.output
    assert out.read_bytes() == b'onnx'
    assert runner.invoke(app, ['inspect', str(out)]).exit_code == 0
    assert runner.invoke(app, ['cache', 'show', str(out)]).exit_code == 0


def test_base_and_all_backend_modules_are_lazy_in_clean_process():
    script = '''
import sys
from sinapsis_framework_converter.registry import ROUTES
for spec in ROUTES.values(): spec.load()
import sinapsis_framework_converter.cli
for module in ['torch','tensorflow','keras','tensorrt','cuda','cupy','pycuda','llmcompressor','transformers','coremltools','onnx','onnxruntime','mlx','unsloth','modelopt']:
    assert module not in sys.modules, module
'''
    subprocess.run([sys.executable, '-c', script], check=True)

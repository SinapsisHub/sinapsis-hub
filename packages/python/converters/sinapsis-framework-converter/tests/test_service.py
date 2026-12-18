"""Pure service tests with recording conversion functions, not fabricated frameworks."""
import json
from pathlib import Path
from threading import Thread
from time import sleep

import pytest

from sinapsis_framework_converter.registry import ROUTES, Route
from sinapsis_framework_converter.schemas import ShapeProfile
from sinapsis_framework_converter.service import ensure_converted


@pytest.fixture
def recorder(monkeypatch):
    calls = []
    def backend(source, output, options):
        calls.append((source, options))
        output.write_bytes(source.read_bytes() + b' converted')
    monkeypatch.setattr(Route, 'load', lambda self: backend)
    return calls


def test_cache_reuses_and_rebuilds_changed_input(tmp_path, recorder):
    source = tmp_path / 'model.pt2'
    output = tmp_path / 'model.onnx'
    source.write_bytes(b'a')
    result = ensure_converted('torch-onnx', source, output, policy='if_missing')
    assert not result.cached and result.revision
    assert ensure_converted('torch-onnx', source, output, policy='if_missing').cached
    assert len(recorder) == 1
    source.write_bytes(b'b')
    rebuilt = ensure_converted('torch-onnx', source, output, policy='if_missing')
    assert not rebuilt.cached and rebuilt.revision != result.revision
    assert output.read_bytes() == b'b converted'
    assert len(recorder) == 2


def test_tampered_artifact_and_options_invalidate(tmp_path, recorder):
    source, output = tmp_path / 'model.pt2', tmp_path / 'model.onnx'
    source.write_bytes(b'a')
    ensure_converted('torch-onnx', source, output, policy='if_missing')
    output.write_bytes(b'tampered')
    assert not ensure_converted('torch-onnx', source, output, policy='if_missing').cached
    assert not ensure_converted('torch-onnx', source, output, {'opset_version': 19}, 'if_missing').cached
    assert len(recorder) == 3


def test_require_existing_never_loads_backend(tmp_path, monkeypatch):
    output = tmp_path / 'model.engine'
    output.write_bytes(b'engine')
    def forbidden(self):
        pytest.fail('require_existing imported a backend')
    monkeypatch.setattr(Route, 'load', forbidden)
    assert ensure_converted('onnx-tensorrt', None, output).path == output
    with pytest.raises(ValueError):
        ensure_converted('onnx-tensorrt', None, tmp_path / 'missing.engine')


def test_preserves_existing_on_failed_force(tmp_path, monkeypatch):
    source, output = tmp_path / 'model.pt2', tmp_path / 'model.onnx'
    source.write_bytes(b'a')
    output.write_bytes(b'original')
    def failing(src, dest, opts):
        dest.write_bytes(b'partial')
        raise RuntimeError('failed')
    monkeypatch.setattr(Route, 'load', lambda self: failing)
    with pytest.raises(RuntimeError, match='failed'):
        ensure_converted('torch-onnx', source, output, policy='force')
    assert output.read_bytes() == b'original'
    assert not list(tmp_path.glob('.sinapsis-convert-*'))


def test_no_unmanaged_overwrite_or_source_overlap(tmp_path, recorder):
    source, output = tmp_path / 'model.pt2', tmp_path / 'model.onnx'
    source.write_bytes(b'a')
    output.write_bytes(b'old')
    with pytest.raises(FileExistsError):
        ensure_converted('torch-onnx', source, output, policy='if_missing')
    assert output.read_bytes() == b'old'
    with pytest.raises(ValueError, match='overlap'):
        ensure_converted('torch-tensorrt', source, source, policy='force')
    assert not recorder


def test_directory_artifact_and_auxiliary_recipe_invalidation(tmp_path, monkeypatch):
    source, output, recipe = tmp_path / 'model', tmp_path / 'compressed', tmp_path / 'recipe.yaml'
    source.mkdir(); (source / 'config.json').write_text('{}'); recipe.write_text('v1')
    calls = []
    def backend(src, dest, opts):
        calls.append(opts.recipe_path.read_text()); dest.mkdir(); (dest / 'model.safetensors').write_bytes(b'weights')
    monkeypatch.setattr(Route, 'load', lambda self: backend)
    opts = {'recipe_path': str(recipe)}
    ensure_converted('hf-compressed', source, output, opts, 'if_missing')
    assert ensure_converted('hf-compressed', source, output, opts, 'if_missing').cached
    recipe.write_text('v2')
    assert not ensure_converted('hf-compressed', source, output, opts, 'if_missing').cached
    assert calls == ['v1', 'v2']


def test_concurrent_conversion_runs_once(tmp_path, monkeypatch):
    source, output = tmp_path / 'model.pt2', tmp_path / 'model.onnx'
    source.write_bytes(b'a')
    calls, results, errors = [], [], []
    def backend(src, dest, opts):
        calls.append(1); sleep(0.05); dest.write_bytes(b'converted')
    monkeypatch.setattr(Route, 'load', lambda self: backend)
    def run():
        try:
            results.append(ensure_converted('torch-onnx', source, output, policy='if_missing'))
        except Exception as exc:
            errors.append(exc)
    threads = [Thread(target=run) for _ in range(2)]
    for thread in threads: thread.start()
    for thread in threads: thread.join()
    assert not errors and len(calls) == 1 and len(results) == 2
    assert sorted(r.cached for r in results) == [False, True]


def test_sidecars_are_not_silently_lost(tmp_path, monkeypatch):
    source, output = tmp_path / 'model.pt2', tmp_path / 'model.onnx'
    source.write_bytes(b'a')
    def backend(src, dest, opts):
        dest.write_bytes(b'graph'); (dest.parent / 'weights.data').write_bytes(b'weights')
    monkeypatch.setattr(Route, 'load', lambda self: backend)
    with pytest.raises(ValueError, match='sidecar'):
        ensure_converted('torch-onnx', source, output, policy='force')
    assert not output.exists()


def test_strict_options_and_profile_bounds():
    ShapeProfile(min=[1, 3], opt=[2, 3], max=[4, 3])
    with pytest.raises(ValueError): ShapeProfile(min=[2, 3], opt=[1, 3], max=[4, 3])
    with pytest.raises(ValueError): ShapeProfile(min=[1], opt=[1, 3], max=[4, 3])
    with pytest.raises(ValueError): ROUTES['torch-onnx'].options(opset_version=1)
    with pytest.raises(ValueError): ROUTES['onnx-tensorrt'].options(workspace_size_mb=-1)
    with pytest.raises(ValueError): ROUTES['hf-compressed'].options(recipe_path='recipe.yaml', unknown='x')

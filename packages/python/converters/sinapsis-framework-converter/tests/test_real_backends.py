"""Tiny real local backend tests; no network model downloads."""
import os
from pathlib import Path

import pytest

from sinapsis_framework_converter.backends.pytorch import load_program
from sinapsis_framework_converter.registry import ROUTES
from sinapsis_framework_converter.service import ensure_converted


@pytest.fixture
def tiny_exported_program(tmp_path):
    torch = pytest.importorskip('torch')
    model = torch.nn.Linear(4, 2).eval()
    with torch.no_grad():
        model.weight.fill_(0.5); model.bias.zero_()
    input_tensor = torch.ones(1, 4)
    path = tmp_path / 'tiny.pt2'
    torch.export.save(torch.export.export(model, (input_tensor,)), path)
    return path, input_tensor


def test_real_torch_exported_program(tiny_exported_program):
    torch = pytest.importorskip('torch')
    path, tensor = tiny_exported_program
    exported = load_program(path)
    torch.testing.assert_close(exported.module()(tensor), torch.tensor([[2.0, 2.0]]))


@pytest.mark.integration
def test_real_torch_onnx_numeric_equivalence(tiny_exported_program, tmp_path):
    pytest.importorskip('onnx'); pytest.importorskip('onnxscript'); ort = pytest.importorskip('onnxruntime')
    path, tensor = tiny_exported_program
    result = ensure_converted('torch-onnx', path, tmp_path / 'tiny.onnx', policy='force')
    import numpy as np
    session = ort.InferenceSession(str(result.path), providers=['CPUExecutionProvider'])
    output = session.run(None, {session.get_inputs()[0].name: tensor.numpy()})[0]
    np.testing.assert_allclose(output, [[2.0, 2.0]], rtol=1e-5)


@pytest.mark.integration
def test_real_tensorflow_litert(tmp_path):
    tf = pytest.importorskip('tensorflow')
    model = tf.keras.Sequential([tf.keras.Input((4,)), tf.keras.layers.Dense(2)])
    source = tmp_path / 'model.keras'; model.save(source)
    saved = ensure_converted('keras-savedmodel', source, tmp_path / 'saved_model', policy='force')
    result = ensure_converted('tensorflow-litert', saved.path, tmp_path / 'model.tflite', policy='force')
    assert result.path.read_bytes()[4:8] == b"TFL3"
    from ai_edge_litert.compiled_model import CompiledModel

    compiled = CompiledModel.from_file(str(result.path))
    assert compiled.get_signature_list()


def _assert_qdq_precision(model, variant):
    """Require typed quantization, not merely a graph containing Q/DQ nodes."""
    import onnx

    graph = model.graph
    assert {"QuantizeLinear", "DequantizeLinear"} <= {node.op_type for node in graph.node}
    expected = {"int8": onnx.TensorProto.INT8, "fp8": onnx.TensorProto.FLOAT8E4M3FN}[variant]
    types = {tensor.name: tensor.data_type for tensor in graph.initializer}
    types.update({value.name: value.type.tensor_type.elem_type for value in graph.value_info})
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value" and attr.type == onnx.AttributeProto.TENSOR:
                    types[node.output[0]] = attr.t.data_type
    quantized_types = set()
    for node in graph.node:
        if node.op_type != "QuantizeLinear":
            continue
        # Explicit output_dtype (opset 21+) or the typed zero point determines Q's dtype.
        output_dtype = next((attr.i for attr in node.attribute if attr.name == "output_dtype"), 0)
        if not output_dtype and len(node.input) > 2:
            output_dtype = types.get(node.input[2], 0)
        if not output_dtype:
            output_dtype = types.get(node.output[0], 0)
        quantized_types.add(output_dtype)
    assert expected in quantized_types, f"No {variant} activation Q nodes found: {quantized_types}"
    if variant == "fp8":
        assert any(op.domain in {"", "ai.onnx"} and op.version >= 19 for op in model.opset_import)


@pytest.mark.parametrize("variant", ["int8", "fp8"])
def test_qdq_precision_distinguishes_int8_from_fp8(variant):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    dtype = {"int8": TensorProto.INT8, "fp8": TensorProto.FLOAT8E4M3FN}[variant]
    graph = helper.make_graph(
        [helper.make_node("QuantizeLinear", ["x", "scale", "zero"], ["q"]),
         helper.make_node("DequantizeLinear", ["q", "scale", "zero"], ["y"])],
        "qdq", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        [helper.make_tensor("scale", TensorProto.FLOAT, [], [1.0]),
         helper.make_tensor("zero", dtype, [], b"\x00", raw=True)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    onnx.checker.check_model(model)
    _assert_qdq_precision(model, variant)
    with pytest.raises(AssertionError, match="activation Q nodes"):
        _assert_qdq_precision(model, "fp8" if variant == "int8" else "int8")


@pytest.mark.integration
@pytest.mark.parametrize('route', list(ROUTES))
def test_real_configured_backend(route, tmp_path):
    """Each route has an opt-in real SDK gate, using explicitly provided local fixtures.

    Set SINAPSIS_CONVERTER_TEST_ROUTE and SINAPSIS_CONVERTER_FIXTURES to a directory
    containing the matching packaged config's source/options, relative to that directory.
    Selected route fails on missing dependencies or invalid artifacts; no importorskip.
    """
    if os.getenv('SINAPSIS_CONVERTER_TEST_ROUTE') != route:
        pytest.skip('Select one real backend per isolated environment')
    fixtures = Path(os.environ['SINAPSIS_CONVERTER_FIXTURES']).resolve(strict=True)
    import yaml
    from sinapsis_framework_converter import templates
    from sinapsis.template import TemplateMetadata
    from sinapsis.data_transport import DataContainer
    config_file = Path(templates.__file__).parents[1] / 'configs' / (route.replace('-', '_') + '.yaml')
    item = yaml.safe_load(config_file.read_text())['templates'][1]
    attrs = item['attributes']; attrs['model_path'] = str(fixtures / attrs['model_path'])
    attrs['output_path'] = str(fixtures / attrs['output_path'] if os.getenv('SINAPSIS_TEST_KEEP_ARTIFACTS') == '1' else tmp_path / Path(attrs['output_path']).name)
    if route == 'onnx-tensorrt':
        variant = os.getenv('SINAPSIS_TEST_TRT_VARIANT', 'fp32')
        if variant not in {'fp32', 'tf32', 'fp16', 'int8', 'fp8'}:
            pytest.fail(f'Unknown TensorRT fixture variant: {variant}')
        if variant != 'fp32':
            if variant != 'tf32':
                attrs['model_path'] = str(fixtures / 'models' / f'yolo11n_{variant}.onnx')
            attrs['output_path'] = str(Path(attrs['output_path']).with_name(f'yolo11n_{variant}.engine'))
    if not Path(attrs['model_path']).exists():
        pytest.fail(f"Missing prepared source {attrs['model_path']}; run the documented model fixture preparation first")
    if route == 'onnx-tensorrt' and variant in {'fp16', 'int8', 'fp8'}:
        import onnx

        source = onnx.load(attrs['model_path'])
        baseline = onnx.load(fixtures / 'models/yolo11n.onnx')
        onnx.checker.check_model(source)
        # Keep packet preprocessing unchanged: names and types of model I/O. Shapes are checked at execution.
        def signature(graph):
            return [(value.name, value.type.tensor_type.elem_type) for value in (*graph.input, *graph.output)]

        assert signature(source.graph) == signature(baseline.graph), 'Reduced-precision graph changed the I/O contract'
        if variant == 'fp16':
            assert any(value.data_type == onnx.TensorProto.FLOAT16 for value in source.graph.initializer), 'No FP16 weights found'
        else:
            _assert_qdq_precision(source, variant)
    options = attrs.get('conversion_args', {}).copy()
    if route == 'onnx-tensorrt':
        expected_tf32 = variant == 'tf32'
        if 'SINAPSIS_TEST_ALLOW_TF32' in os.environ:
            explicit = ROUTES[route].options.model_validate(
                {'allow_tf32': os.environ['SINAPSIS_TEST_ALLOW_TF32']}
            ).allow_tf32
            assert explicit == expected_tf32, 'TF32 setting conflicts with selected fixture variant'
        options['allow_tf32'] = expected_tf32
    opts = ROUTES[route].options.model_validate(options)
    for name, value in opts.model_dump().items():
        if isinstance(value, Path): setattr(opts, name, fixtures / value)
    attrs['conversion_args'] = opts.model_dump(mode='json'); attrs['conversion_policy'] = 'force'
    attrs['metadata'] = TemplateMetadata(template_instance_name=item['template_name'], agent_name='backend_test')
    template = getattr(templates, item['class_name'])(attrs)
    container = template.execute(DataContainer())
    assert len(container.files) == 1
    assert Path(container.files[0].content) == Path(attrs["output_path"]).resolve()
    assert Path(container.files[0].content).exists()

"""Selected real converted artifact acceptance gates; no implicit downloads.

These tests deliberately run independently of conversion SDKs. Install the matching
production integration in an isolated environment. Select SINAPSIS_DEPLOYMENT_PAIR.
"""
import os
from pathlib import Path

import numpy as np
import pytest


PAIRS = {
    "torch-onnx": ("artifacts/mobilenet_v2.onnx", "mobilenet", "sinapsis_onnxruntime"),
    "onnx-optimize": ("artifacts/yolo11n_optimized.onnx", "yolo", "sinapsis_onnxruntime"),
    "onnx-ort": ("artifacts/yolo11n_ort/*.ort", "yolo", "sinapsis_onnxruntime"),
    "onnx-quantize": ("artifacts/distilbert_int8.onnx", "distilbert", "sinapsis_onnxruntime"),
    "onnx-tensorrt": ("artifacts/yolo11n.engine", "yolo", "sinapsis_tensorrt"),
    "onnx-openvino": ("artifacts/yolo11n_ir/model.xml", "yolo", "sinapsis_openvino"),
    "torch-openvino": ("artifacts/mobilenet_v2_ir/model.xml", "mobilenet", "sinapsis_openvino"),
    "torch-coreml": ("artifacts/mobilenet_v2.mlpackage", "mobilenet", "sinapsis_coreml"),
    "coreml-optimize": ("artifacts/mobilenet_v2_int8.mlpackage", "mobilenet", "sinapsis_coreml"),
    "hf-coreml": ("artifacts/distilbert.mlpackage", "distilbert", "sinapsis_coreml"),
    "torch-coreai": ("artifacts/mobilenet_v2.aimodel", "mobilenet", "sinapsis_coreai"),
    "hf-coreai": ("artifacts/distilbert.aimodel", "distilbert", "sinapsis_coreai"),
    "coreai-optimize": ("artifacts/distilbert_w4.aimodel", "distilbert", "sinapsis_coreai"),
    "torch-executorch": ("artifacts/mobilenet_v2.pte", "mobilenet", "sinapsis_executorch"),
    "torch-litert": ("artifacts/mobilenet_v2_torch.tflite", "mobilenet", "sinapsis_litert"),
    "tensorflow-litert": ("artifacts/mobilenet_v2_keras.tflite", "keras", "sinapsis_litert"),
    "litert-optimize": ("artifacts/mobilenet_v2_int8.tflite", "keras", "sinapsis_litert"),
}


def root_for(pair):
    if os.getenv("SINAPSIS_DEPLOYMENT_PAIR") != pair:
        pytest.skip("Select deployment pair")
    return Path(os.environ["SINAPSIS_CONVERTER_FIXTURES"]).resolve(strict=True)


def arrays(root, name):
    with np.load(root / "data" / f"{name}.npz", allow_pickle=False) as data:
        return {n: data[n] for n in data.files}


def tolerance():
    return {"rtol": float(os.getenv("SINAPSIS_TEST_RTOL", "0.01")),
            "atol": float(os.getenv("SINAPSIS_TEST_ATOL", "0.001"))}


@pytest.mark.integration
@pytest.mark.parametrize("route", list(PAIRS))
def test_graph_deployment(route):
    from importlib import import_module
    import json
    root = root_for(route)
    relative, fixture, module = PAIRS[route]
    candidates = sorted(root.glob(relative))
    if os.getenv("SINAPSIS_TEST_MODEL"):
        candidates = [Path(os.environ["SINAPSIS_TEST_MODEL"])]
    assert len(candidates) == 1, f"Expected one model matching {relative}, got {candidates}"
    model = candidates[0].resolve(strict=True)
    inputs = arrays(root, fixture + "_inputs")
    reference = arrays(root, fixture + "_reference")
    # Only explicit name substitutions for exporters that rename graph ports.
    rename = json.loads(os.getenv("SINAPSIS_TEST_INPUT_MAP", "{}"))
    inputs = {rename.get(n,n):v for n,v in inputs.items()}
    options = json.loads(os.getenv("SINAPSIS_TEST_OPTIONS", "{}"))
    if module == "sinapsis_executorch":
        options = {"method":"forward", "input_names":list(inputs), "output_names":list(reference), **options}
    if module == "sinapsis_litert":
        # Inspect the actual signature, do not guess LiteRT output names.
        from ai_edge_litert.compiled_model import CompiledModel, HardwareAccelerator
        signature = options.get("signature", "serving_default")
        probe = CompiledModel.from_file(str(model), getattr(HardwareAccelerator, options.get("accelerator", "CPU")))
        spec = probe.get_signature_list()[signature]
        if len(inputs) == len(spec["inputs"]) == 1 and not rename:
            inputs = {next(iter(spec["inputs"])):next(iter(inputs.values()))}
        assert len(spec["outputs"]) == len(reference) == 1
        output_name = next(iter(spec["outputs"]))
        expected = next(iter(reference.values()))
        options = {"signature":signature,"accelerator":"CPU","output_shapes":{output_name:list(expected.shape)},
                   "output_dtypes":{output_name:str(expected.dtype)},**options}
        del probe
    runtime = import_module(module + ".runtime").ModelRuntime(model, **options)
    try:
        results = runtime.run(inputs)
        assert len(results) == len(reference)
        if len(results) == 1:
            np.testing.assert_allclose(next(iter(results.values())), next(iter(reference.values())), **tolerance())
        else:
            assert results.keys() == reference.keys()
            for name in results:
                np.testing.assert_allclose(results[name], reference[name], **tolerance())
    finally:
        runtime.close()


@pytest.mark.integration
def test_torch_tensorrt_exported_program():
    root = root_for("torch-tensorrt")
    import torch
    import torch_tensorrt  # registers operators before loading the converted program
    assert torch_tensorrt is not None
    model = torch.export.load(root / "artifacts/mobilenet_v2_trt.pt2").module()
    inputs = arrays(root, "mobilenet_inputs")
    reference = arrays(root, "mobilenet_reference")
    with torch.inference_mode():
        result = model(torch.from_numpy(inputs["images"]).to("cuda"))
    np.testing.assert_allclose(result.cpu().numpy(), reference["logits"], **tolerance())


@pytest.mark.integration
def test_keras_savedmodel():
    root = root_for("keras-savedmodel")
    import tensorflow as tf
    model = tf.saved_model.load(str(root / "artifacts/keras_saved_model"))
    inputs = arrays(root, "keras_inputs")
    output = model.serve(tf.convert_to_tensor(inputs["images"]))
    np.testing.assert_allclose(output.numpy(), arrays(root, "keras_reference")["probabilities"], **tolerance())


@pytest.mark.integration
@pytest.mark.parametrize("route,filename", [("hf-gguf", "qwen-f16.gguf"), ("gguf-quantize", "qwen-q4.gguf")])
def test_gguf_with_existing_template(route, filename):
    root = root_for(route)
    from sinapsis.data_transport import DataContainer, TextPacket
    from sinapsis.template import TemplateMetadata
    from sinapsis_chatbots_base.templates.text_to_llm_conversation import TextToLLMConversation
    from sinapsis_llama_cpp.templates import LLaMACPPTextCompletion
    artifact = root / "artifacts" / filename
    assert artifact.is_file()
    container = DataContainer(texts=[TextPacket(content="Name two planets in our solar system.")])
    prep = TextToLLMConversation({"metadata":TemplateMetadata(template_instance_name="Prompt",agent_name="test")})
    prep.execute(container)
    template = LLaMACPPTextCompletion({"metadata":TemplateMetadata(template_instance_name="Generate",agent_name="test"),
        "init_args":{"llm_model_name":str(artifact.parent),"llm_model_file":artifact.name,"n_ctx":2048,
                     "n_gpu_layers":int(os.getenv("SINAPSIS_TEST_GPU_LAYERS","0"))},
        "completion_args":{"max_tokens":64,"temperature":0.0}})
    try:
        assert template.execute(container) is container
        assert container.llm_conversations[0].response
    finally:
        template._shut_down()

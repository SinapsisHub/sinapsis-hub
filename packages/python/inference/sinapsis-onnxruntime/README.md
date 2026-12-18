<h1 align="center">
<br>
<a href="https://sinapsis.tech/">
  <img
    src="https://github.com/SinapsisHub/brand-resources/blob/main/public/logo/sinapsis-logo-horizontal-dark-brand.png?raw=true"
    alt="Sinapsis"
    width="300">
</a>
<br>
Sinapsis ONNX Runtime
<br>
</h1>

<h3 align="center">Execute ONNX models on supported CPU and accelerator providers.</h3>

[Documentation](https://docs.sinapsis.tech/docs/latest) · [Tutorials](https://docs.sinapsis.tech/docs/latest/tutorials) · [Repository](https://github.com/SinapsisHub/sinapsis-hub) · [Issues](https://github.com/SinapsisHub/sinapsis-hub/issues) · [Discord](https://discord.gg/uuBqQqu2vS)

> **Alpha release:** Intended for evaluation and integration testing, not production deployments.

Run preconverted models with onnxruntime inside Sinapsis Agents. This inference package executes model artifacts, not training or conversion. It keeps a runtime/session resident and processes canonical packet contents in place. The backend is interchangeable with other compatible inference Templates when model interfaces match.

## Contents

- [Installation](#installation)
- [Models and fixtures](#models-and-fixtures)
- [Templates and data contract](#templates-and-data-contract)
- [Quick start: run an Agent](#quick-start-run-an-agent)
- [Specialize for a model](#specialize-for-a-model)
- [Numerical test on real hardware](#numerical-test-on-real-hardware)
- [Troubleshooting](#troubleshooting)
- [License](#license)

## Installation

Python 3.13+, Sinapsis 1.x. Target: CPU on supported wheels; CUDA with matching CUDA/cuDNN libraries. CPU and CUDA extras are mutually exclusive. Set provider to CUDAExecutionProvider for the GPU extra. Missing accelerator/provider fails instead of silently falling back. This adapter returns CPU NumPy outputs; device I/O binding is not implemented.

Install the alpha distribution from PyPI:

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install --prerelease allow 'sinapsis-onnxruntime==1.0.0a1' \
    sinapsis-cli \
    'sinapsis-data-readers[opencv]' \
    'sinapsis-generic-data-tools[cv2,numpy]' \
    'sinapsis-tensor-tools>=1.0.0a1,<2'
```

## Models and fixtures

The reference workload is **Glassbox YOLO11n**. Required artifact: `models/yolo11n.onnx` relative to your working directory. Prepare the model in a separate development environment with `sinapsis-framework-converter`, the appropriate export extra and fixture dependencies `glassbox-yolo onnxruntime pillow`. Use a representative local RGB photo; the preparer produces resized images, model inputs and reference outputs from the original model or exported reference graph. It never downloads models during production inference.

```bash
python -m sinapsis_framework_converter.testing.prepare_models glassbox --root /absolute/path/to/fixtures --image /absolute/path/to/photo.jpg
```

The fixture command exports the ONNX graph directly; no further conversion is needed. Copy the model artifact and `images/yolo/` to the inference working directory; copy `data/yolo_inputs.npz` and `data/yolo_reference.npz` as well for numerical testing.

## Templates and data contract

| Template | Input | Output |
|---|---|---|
| `ONNXRuntimeInference` | Existing numerical packet contents already in model shape | Raw model outputs replace selected packet contents |
| `ONNXRuntimeImageInference` | Preprocessed HWC NumPy image packets | Raw model outputs replace each image's content; adds batch/layout only |

Exactly one DataContainer enters and leaves each Template. Unselected packets, identity, metadata and annotations are retained; the raw numerical result is **not necessarily a display-ready image**. Do not pass detection features straight to an image writer. Use task-specific decoding/annotation Templates or override postprocessing; branch before inference if you need original image pixels. No data is exchanged through `generic_data`.

Common attributes: `model_path` (required trusted local artifact); `input_bindings` (model input name → `collection`, optional zero-based `index`); `output_bindings` (list of model output `name`, target `collection`, optional `index`). Collections are images, texts, audios and time_series. Missing/unequal aligned inputs raise; all selected collections empty is a no-op. Fixed-index inputs broadcast. Multiple outputs must bind distinct existing packets or use a custom postprocessor. An unnamed output binding selects a sole model output. `input_name` and `layout` (`NCHW`/`NHWC`) configure the image variant. Backend settings: provider=CPUExecutionProvider; device_id=0.

## Quick start: run an Agent

Run from the fixture directory with the artifact and `images/yolo/sample.png` present. The folder reader returns RGB image packets. The packaged Agent explicitly selects the model's expected color space and applies its numerical preprocessing. The prepared photo is already resized to the model's expected dimensions. Change the model's input name to its actual signature if needed.

The package includes runnable Agent configurations. From the directory containing the model artifact and inputs, run:

```bash
CFG="$(python -c 'from importlib.resources import files; print(files("sinapsis_onnxruntime").joinpath("configs"))')"
sinx local jobs run "$CFG/onnxruntimeimageinference.yaml"
```

The package also includes `onnxruntimeinference.yaml`. To adapt the model path, input bindings, or other attributes, copy the appropriate configuration to your working directory, edit it, and run the resulting Agent:

```bash
cp "$CFG/onnxruntimeimageinference.yaml" agent.yaml
sinx local jobs run agent.yaml
```

Both examples produce raw numerical model outputs. Add model-specific decoding or annotation Templates downstream if you need semantic results.

## Specialize for a model

```python
from sinapsis.data_transport import DataContainer
from sinapsis_onnxruntime.templates import ONNXRuntimeInference

class MyModel(ONNXRuntimeInference):
    """Example: expose the first image and first numerical text packet to a two-input graph."""

    def pre_process_data(self, container: DataContainer):
        return {"images": container.images[0].content,
                "input_ids": container.texts[0].content}

    def post_process_data(self, container: DataContainer, outputs):
        # For a custom model with a single output called logits.
        container.texts[0].content = outputs[0]["logits"]
        return container
```

Use this extension pattern with a model that accepts both image data and numerical text tokens. Override either hook, `infer`, or `execute` for model-specific batching, multimodal association, iterative inference or annotations. All graph-local mappings stay inside the Template. Existing SplitDataFlow/MergeDataFlow Templates control branches and deep-copy isolation; a runtime does not fork the Agent or deep-copy containers.

## Numerical test on real hardware

From this package's source directory, with the actual Sinapsis installation and dependencies active:

```bash
uv pip install pytest pyyaml
SINAPSIS_TEST_PACKAGE=sinapsis-onnxruntime \
SINAPSIS_TEST_FIXTURES=/absolute/path/to/fixtures \
python -m pytest tests/test_inference.py -k real_model_packets -v
```

Both Templates run two packets and compare against the saved reference; set `SINAPSIS_TEST_PREPROCESSING=1` to run the actual color/cast/normalize/layout Templates on the prepared PNG before inference (install the reader/transform packages above); tests verify identity, unrelated text preservation and output stability after a subsequent call. Set `SINAPSIS_TEST_MODEL` for a different artifact. Use `SINAPSIS_TEST_INPUT_NAME` if the actual graph name differs from the YAML, and `SINAPSIS_TEST_TEMPLATE_OPTIONS` JSON to override backend attributes. The tests automatically use the sole output for single-output graphs; multi-output models need explicit bindings and a task-specific test. Defaults: rtol=0.01, atol=0.001; override `SINAPSIS_TEST_RTOL`/`SINAPSIS_TEST_ATOL` for documented precision/quantization differences. Compare task accuracy separately rather than relax tolerances until a test passes. Canonical schema validation is in `tests/test_configs.py`; it requires the real framework and the dependencies used by the Agent.

## Troubleshooting

Model-loading errors usually mean an incompatible artifact, SDK or hardware; regenerate the artifact for the deployment environment. Shape/dtype errors mean the model's actual signature and upstream preprocessing disagree. The common Image variant expects HWC before adding a batch dimension. Do not double-normalize or double-batch. If discovery fails, install the reader and transformation packages listed above and inspect `sinx local templates show-all --names-only`. If output bindings cannot represent the model's result, implement the task-specific postprocessor instead of creating a dictionary-based Agent edge.

## Text generation
Install the optional dependency group:
```bash
uv pip install --prerelease allow 'sinapsis-onnxruntime[genai]==1.0.0a1' sinapsis-cli sinapsis-data-readers
```
Requires a preconverted CPU GenAI directory containing `genai_config.json`, graph, tokenizer and chat template. `ORTGenAIStreamingTextGeneration` emits native token deltas. The separate `optimum` extra provides `ONNXOptimumTextGeneration` for Optimum ONNX exports; unlike the native GenAI adapter that extra requires Torch and Transformers.

Use the packaged `configs/ortgenaitextgeneration.yaml` as an agent configuration.
Set `init_args.llm_model_name` to your converted model directory and run:
```bash
sinx local jobs run ortgenaitextgeneration.yaml
```
`TextInput → TextToLLMConversation → ORTGenAITextGeneration` preserves the conversation packet contract.
Set a small `completion_args.max_tokens` for a smoke check. No model is downloaded or exported by the inference template.

## License

`sinapsis-onnxruntime` is available under your choice of the [MIT License](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE). Model weights and third-party runtimes may be subject to separate license terms.

<h1 align="center">
<br>
<a href="https://sinapsis.tech/">
  <img
    src="https://github.com/SinapsisHub/brand-resources/blob/main/public/logo/sinapsis-logo-horizontal-dark-brand.png?raw=true"
    alt="Sinapsis"
    width="300">
</a>
<br>
Sinapsis ExecuTorch
<br>
</h1>

<h3 align="center">Execute exported PyTorch models with ExecuTorch.</h3>

[Documentation](https://docs.sinapsis.tech/docs/latest) · [Tutorials](https://docs.sinapsis.tech/docs/latest/tutorials) · [Repository](https://github.com/SinapsisHub/sinapsis-hub) · [Issues](https://github.com/SinapsisHub/sinapsis-hub/issues) · [Discord](https://discord.gg/uuBqQqu2vS)

> **Alpha release:** Intended for evaluation and integration testing, not production deployments.

Run preconverted models with executorch inside Sinapsis Agents. This inference package executes model artifacts, not training or conversion. It keeps a runtime/session resident and processes canonical packet contents in place. The backend is interchangeable with other compatible inference Templates when model interfaces match.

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

Python 3.13+, Sinapsis 1.x. Target: supported CPU Python host runtime. ExecuTorch Python uses Torch tensors and therefore requires Torch. Native mobile deployment may use a different C++ runtime. Input/output names are local aliases for ordered model arguments/results; maintain positional order.

Install the alpha distribution from PyPI:

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install --prerelease allow 'sinapsis-executorch==1.0.0a1' \
    sinapsis-cli \
    'sinapsis-data-readers[opencv]' \
    'sinapsis-generic-data-tools[cv2,numpy]' \
    'sinapsis-tensor-tools>=1.0.0a1,<2'
```

## Models and fixtures

The reference workload is **Torchvision MobileNetV2 ImageNet V2**. Required artifact: `artifacts/mobilenet_v2.pte` relative to your working directory. Prepare the model in a separate development environment with `sinapsis-framework-converter`, the appropriate export extra and fixture dependencies `torch torchvision pillow`. Use a representative local RGB photo; the preparer produces resized images, model inputs and reference outputs from the original model or exported reference graph. It never downloads models during production inference.

```bash
python -m sinapsis_framework_converter.testing.prepare_models mobile --root /absolute/path/to/fixtures --image /absolute/path/to/photo.jpg
```

Install the converter extra for `torch-executorch` in that environment (`sinapsis-convert formats --route torch-executorch` reports the extra); then from the fixture root copy and run its packaged `torch_executorch.yaml` with `sinx local jobs run`. See the converter README for the full fixture procedure. Copy the model artifact and `images/mobilenet/` to the inference working directory; copy `data/mobilenet_inputs.npz` and `data/mobilenet_reference.npz` as well for numerical testing.

## Templates and data contract

| Template | Input | Output |
|---|---|---|
| `ExecuTorchInference` | Existing numerical packet contents already in model shape | Raw model outputs replace selected packet contents |
| `ExecuTorchImageInference` | Preprocessed HWC NumPy image packets | Raw model outputs replace each image's content; adds batch/layout only |

Exactly one DataContainer enters and leaves each Template. Unselected packets, identity, metadata and annotations are retained; the raw numerical result is **not necessarily a display-ready image**. Do not pass detection features straight to an image writer. Use task-specific decoding/annotation Templates or override postprocessing; branch before inference if you need original image pixels. No data is exchanged through `generic_data`.

Common attributes: `model_path` (required trusted local artifact); `input_bindings` (model input name → `collection`, optional zero-based `index`); `output_bindings` (list of model output `name`, target `collection`, optional `index`). Collections are images, texts, audios and time_series. Missing/unequal aligned inputs raise; all selected collections empty is a no-op. Fixed-index inputs broadcast. Multiple outputs must bind distinct existing packets or use a custom postprocessor. An unnamed output binding selects a sole model output. `input_name` and `layout` (`NCHW`/`NHWC`) configure the image variant. Backend settings: method=forward; input_names=[images]; output_names=[output].

## Quick start: run an Agent

Run from the fixture directory with the artifact and `images/mobilenet/sample.png` present. The folder reader returns RGB image packets. The packaged Agent explicitly selects the model's expected color space and applies its numerical preprocessing. The prepared photo is already resized to the model's expected dimensions. Change the model's input name to its actual signature if needed.

The package includes runnable Agent configurations. From the directory containing the model artifact and inputs, run:

```bash
CFG="$(python -c 'from importlib.resources import files; print(files("sinapsis_executorch").joinpath("configs"))')"
sinx local jobs run "$CFG/executorchimageinference.yaml"
```

The package also includes `executorchinference.yaml`. To adapt the model path, input bindings, or other attributes, copy the appropriate configuration to your working directory, edit it, and run the resulting Agent:

```bash
cp "$CFG/executorchimageinference.yaml" agent.yaml
sinx local jobs run agent.yaml
```

Both examples produce raw numerical model outputs. Add model-specific decoding or annotation Templates downstream if you need semantic results.

## Specialize for a model

```python
from sinapsis.data_transport import DataContainer
from sinapsis_executorch.templates import ExecuTorchInference

class MyModel(ExecuTorchInference):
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
SINAPSIS_TEST_PACKAGE=sinapsis-executorch \
SINAPSIS_TEST_FIXTURES=/absolute/path/to/fixtures \
python -m pytest tests/test_inference.py -k real_model_packets -v
```

Both Templates run two packets and compare against the saved reference; set `SINAPSIS_TEST_PREPROCESSING=1` to run the actual color/cast/normalize/layout Templates on the prepared PNG before inference (install the reader/transform packages above); tests verify identity, unrelated text preservation and output stability after a subsequent call. Set `SINAPSIS_TEST_MODEL` for a different artifact. Use `SINAPSIS_TEST_INPUT_NAME` if the actual graph name differs from the YAML, and `SINAPSIS_TEST_TEMPLATE_OPTIONS` JSON to override backend attributes. The tests automatically use the sole output for single-output graphs; multi-output models need explicit bindings and a task-specific test. Defaults: rtol=0.01, atol=0.001; override `SINAPSIS_TEST_RTOL`/`SINAPSIS_TEST_ATOL` for documented precision/quantization differences. Compare task accuracy separately rather than relax tolerances until a test passes. Canonical schema validation is in `tests/test_configs.py`; it requires the real framework and the dependencies used by the Agent.

## Troubleshooting

Model-loading errors usually mean an incompatible artifact, SDK or hardware; regenerate the artifact for the deployment environment. Shape/dtype errors mean the model's actual signature and upstream preprocessing disagree. The common Image variant expects HWC before adding a batch dimension. Do not double-normalize or double-batch. If discovery fails, install the reader and transformation packages listed above and inspect `sinx local templates show-all --names-only`. If output bindings cannot represent the model's result, implement the task-specific postprocessor instead of creating a dictionary-based Agent edge.

## Text generation
Install the optional dependency group:
```bash
uv pip install --prerelease allow 'sinapsis-executorch[llm]==1.0.0a1' sinapsis-cli sinapsis-data-readers
```
Requires a previously exported Optimum ExecuTorch LLM directory containing the PTE, tokenizer and companion files. The exported model determines the sampling policy and maximum context. This Python adapter uses Optimum and Transformers; the existing graph runtime does not require the LLM extra.

Use the packaged `configs/executorchtextgeneration.yaml` as an agent configuration.
Set `init_args.llm_model_name` to your converted model directory and run:
```bash
sinx local jobs run executorchtextgeneration.yaml
```
`TextInput → TextToLLMConversation → ExecuTorchTextGeneration` preserves the conversation packet contract.
Set a small `completion_args.max_tokens` for a smoke check. No model is downloaded or exported by the inference template.

## License

`sinapsis-executorch` is available under your choice of the [MIT License](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE). Model weights and third-party runtimes may be subject to separate license terms.

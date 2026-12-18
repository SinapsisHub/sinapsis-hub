<h1 align="center">
<br>
<a href="https://sinapsis.tech/">
  <img
    src="https://github.com/SinapsisHub/brand-resources/blob/main/public/logo/sinapsis-logo-horizontal-dark-brand.png?raw=true"
    alt="Sinapsis"
    width="300">
</a>
<br>
Sinapsis Framework Converter
<br>
</h1>

<h3 align="center">Convert, optimize and quantize models for server, mobile and edge deployment.</h3>

[Documentation](https://docs.sinapsis.tech/docs/latest) · [Tutorials](https://docs.sinapsis.tech/docs/latest/tutorials) · [Repository](https://github.com/SinapsisHub/sinapsis-hub) · [Issues](https://github.com/SinapsisHub/sinapsis-hub/issues) · [Discord](https://discord.gg/uuBqQqu2vS)

> **Alpha release:** Intended for evaluation and integration testing, not production deployments.

Sinapsis Templates for converting, quantizing and optimizing models for server, mobile and edge deployment. Each Template uses the public Sinapsis 1.x API and shares its conversion implementation with a standalone Python API and CLI. Agent execution belongs to the existing Sinapsis CLI (`sinx`).

## Contents

- [Installation](#installation)
- [Templates](#templates)
- [ModelOpt ONNX precision preparation](#modelopt-onnx-precision-preparation)
- [Run an Agent](#run-an-agent)
- [Standalone conversion CLI](#standalone-conversion-cli)
- [Testing conversion Agents](#testing-conversion-agents)
- [Production inference and Apple conversion](#production-inference-and-apple-conversion)
- [Real pretrained model fixture preparation](#real-pretrained-model-fixture-preparation)
- [Artifact packet contract](#artifact-packet-contract)
- [Validate deployment artifacts](#validate-deployment-artifacts)
- [License](#license)

## Installation

Python 3.13+ and Sinapsis 1.x. Install from PyPI in a dedicated environment.

Install the alpha distribution from PyPI:

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install --prerelease allow 'sinapsis-framework-converter[llm-compressor]==1.0.0a1' \
    sinapsis-cli
```

Select only the extra required by your conversion route. Run `sinapsis-convert formats` to list routes and extras. Keep separate environments for incompatible SDKs; use the `tensorrt` extra for CUDA 12 or `tensorrt-cu13` for CUDA 13, never both.

### Torch-TensorRT on CUDA 12

For Linux x86-64 with Python 3.13 and CUDA 12.8, the Torch-TensorRT 2.9 wheel's generic
`tensorrt` dependency selects CUDA 13. Install the explicit CUDA 12 distribution and
then the matching Torch-TensorRT wheel without resolving that incorrect dependency:

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install --prerelease allow 'sinapsis-framework-converter==1.0.0a1' \
    sinapsis-cli \
    'https://download-r2.pytorch.org/whl/cu128/torch-2.9.0%2Bcu128-cp313-cp313-manylinux_2_28_x86_64.whl' \
    'tensorrt-cu12==10.13.3.9.post1' 'cuda-bindings>=12.8,<13' \
    'packaging>=24,<27' dllist setuptools
uv pip install --no-deps \
    'https://download.pytorch.org/whl/cu128/torch_tensorrt-2.9.0%2Bcu128-cp313-cp313-manylinux_2_28_x86_64.whl'
python -c 'import torch, torch_tensorrt, tensorrt; assert torch.cuda.is_available()'
```

Do not combine the generic Torch-TensorRT extra with the CUDA 12 extra: the upstream
wheel metadata can pull in the CUDA 13 TensorRT runtime. The explicit CUDA 12
distribution provides the same `tensorrt` module; dependency checkers may report
the absent generic `tensorrt` distribution. No native libraries are replaced by
this workaround. Native TensorRT `.engine` inference does not need Torch-TensorRT.

For reference FP32 validation set `conversion_args.allow_tf32: false` (as in the packaged
`torch_tensorrt.yaml` Agent). The template defaults to allowing TF32, matching the upstream
compiler and ONNX–TensorRT route; enable it explicitly for performance-oriented builds.
Use the same representative input, numerical precision and source model for comparisons.

## Templates

All listed classes are independently discoverable under `sinapsis_framework_converter.templates`. Each has typed `AttributesBaseModel`, UI metadata and a packaged Agent configuration. Select a backend compatible with your model format and target hardware.

| Template | CLI route | Extra | Agent configuration |
|---|---|---|---|
| `HuggingFaceModelQuantizer` | `hf-compressed` | `llm-compressor` | [`hf_compressed.yaml`](src/sinapsis_framework_converter/configs/hf_compressed.yaml) |
| `HuggingFaceGGUFConverter` | `hf-gguf` | `gguf` | [`hf_gguf.yaml`](src/sinapsis_framework_converter/configs/hf_gguf.yaml) |
| `GGUFModelQuantizer` | `gguf-quantize` | `gguf-quantize` | [`gguf_quantize.yaml`](src/sinapsis_framework_converter/configs/gguf_quantize.yaml) |
| `HuggingFaceModelOptimizer` | `hf-modelopt` | `modelopt` | [`hf_modelopt.yaml`](src/sinapsis_framework_converter/configs/hf_modelopt.yaml) |
| `HuggingFaceModelMerger` | `hf-merge` | `peft` | [`hf_merge.yaml`](src/sinapsis_framework_converter/configs/hf_merge.yaml) |
| `HuggingFaceMLXConverter` | `hf-mlx` | `mlx` | [`hf_mlx.yaml`](src/sinapsis_framework_converter/configs/hf_mlx.yaml) |
| `MLXModelQuantizer` | `mlx-quantize` | `mlx` | [`mlx_quantize.yaml`](src/sinapsis_framework_converter/configs/mlx_quantize.yaml) |
| `HuggingFaceExecuTorchConverter` | `hf-executorch` | `llm-executorch` | [`hf_executorch.yaml`](src/sinapsis_framework_converter/configs/hf_executorch.yaml) |
| `HuggingFaceLiteRTConverter` | `hf-litert` | `torch-litert` | [`hf_litert.yaml`](src/sinapsis_framework_converter/configs/hf_litert.yaml) |
| `HuggingFaceONNXConverter` | `hf-onnx` | `llm-onnx` | [`hf_onnx.yaml`](src/sinapsis_framework_converter/configs/hf_onnx.yaml) |
| `HuggingFaceORTGenAIConverter` | `hf-ort-genai` | `llm-ort-genai` | [`hf_ort_genai.yaml`](src/sinapsis_framework_converter/configs/hf_ort_genai.yaml) |
| `HuggingFaceOpenVINOConverter` | `hf-openvino` | `llm-openvino` | [`hf_openvino.yaml`](src/sinapsis_framework_converter/configs/hf_openvino.yaml) |
| `TorchONNXConverter` | `torch-onnx` | `torch-onnx` | [`torch_onnx.yaml`](src/sinapsis_framework_converter/configs/torch_onnx.yaml) |
| `TorchTRTConverter` | `torch-tensorrt` | `torch-tensorrt` | [`torch_tensorrt.yaml`](src/sinapsis_framework_converter/configs/torch_tensorrt.yaml) |
| `ONNXTRTConverter` | `onnx-tensorrt` | `tensorrt` | [`onnx_tensorrt.yaml`](src/sinapsis_framework_converter/configs/onnx_tensorrt.yaml) |
| `TorchCoreMLConverter` | `torch-coreml` | `torch-coreml` | [`torch_coreml.yaml`](src/sinapsis_framework_converter/configs/torch_coreml.yaml) |
| `CoreMLModelOptimizer` | `coreml-optimize` | `coreml` | [`coreml_optimize.yaml`](src/sinapsis_framework_converter/configs/coreml_optimize.yaml) |
| `TorchLiteRTConverter` | `torch-litert` | `torch-litert` | [`torch_litert.yaml`](src/sinapsis_framework_converter/configs/torch_litert.yaml) |
| `TorchExecuTorchConverter` | `torch-executorch` | `executorch` | [`torch_executorch.yaml`](src/sinapsis_framework_converter/configs/torch_executorch.yaml) |
| `KerasTensorFlowConverter` | `keras-savedmodel` | `tensorflow` | [`keras_savedmodel.yaml`](src/sinapsis_framework_converter/configs/keras_savedmodel.yaml) |
| `TensorFlowLiteRTConverter` | `tensorflow-litert` | `tensorflow` | [`tensorflow_litert.yaml`](src/sinapsis_framework_converter/configs/tensorflow_litert.yaml) |
| `LiteRTModelOptimizer` | `litert-optimize` | `tensorflow` | [`litert_optimize.yaml`](src/sinapsis_framework_converter/configs/litert_optimize.yaml) |
| `ONNXModelOptimizer` | `onnx-optimize` | `onnxruntime` | [`onnx_optimize.yaml`](src/sinapsis_framework_converter/configs/onnx_optimize.yaml) |
| `ONNXModelQuantizer` | `onnx-quantize` | `onnxruntime` | [`onnx_quantize.yaml`](src/sinapsis_framework_converter/configs/onnx_quantize.yaml) |
| `ONNXModelAutoCaster` | `onnx-autocast` | `modelopt-onnx` | [`onnx_autocast.yaml`](src/sinapsis_framework_converter/configs/onnx_autocast.yaml) |
| `ONNXModelOptQuantizer` | `onnx-modelopt-quantize` | `modelopt-onnx` | [`onnx_modelopt_quantize.yaml`](src/sinapsis_framework_converter/configs/onnx_modelopt_quantize.yaml) |
| `ONNXORTConverter` | `onnx-ort` | `onnxruntime` | [`onnx_ort.yaml`](src/sinapsis_framework_converter/configs/onnx_ort.yaml) |
| `ONNXOpenVINOConverter` | `onnx-openvino` | `openvino` | [`onnx_openvino.yaml`](src/sinapsis_framework_converter/configs/onnx_openvino.yaml) |
| `TorchOpenVINOConverter` | `torch-openvino` | `torch-openvino` | [`torch_openvino.yaml`](src/sinapsis_framework_converter/configs/torch_openvino.yaml) |
| `HuggingFaceBitsAndBytesQuantizer` | `hf-bitsandbytes` | `bitsandbytes` | [`hf_bitsandbytes.yaml`](src/sinapsis_framework_converter/configs/hf_bitsandbytes.yaml) |
| `HuggingFaceQuarkQuantizer` | `hf-quark` | `quark` | [`hf_quark.yaml`](src/sinapsis_framework_converter/configs/hf_quark.yaml) |
| `HuggingFaceGGUFMultimodalConverter` | `hf-gguf-mmproj` | `gguf` | [`hf_gguf_mmproj.yaml`](src/sinapsis_framework_converter/configs/hf_gguf_mmproj.yaml) |

## ModelOpt ONNX precision preparation

Install `sinapsis-framework-converter[modelopt-onnx]` in a development environment (or `uv pip install -e '.[modelopt-onnx]'` in this checkout). This is independent of the `modelopt` Hugging Face extra and the production `sinapsis-tensorrt` package. The adapter invokes the maintained ModelOpt 0.49 ONNX CLI with the active Python interpreter, without a shell. It uses CPU calibration, stages a private copy of the source, checks the resulting graph and precision, and publishes only a self-contained ONNX file. External-weight ONNX files are not supported by these two routes; consolidate them first when they fit in a single ONNX file.

From a working directory containing the prepared Glassbox model and calibration data:

```bash
sinapsis-convert optimize --route onnx-autocast \
    --source models/yolo11n.onnx --output models/yolo11n_fp16.onnx \
    --option low_precision_type=fp16 --option keep_io_types=true

sinapsis-convert quantize --route onnx-modelopt-quantize \
    --source models/yolo11n.onnx --output models/yolo11n_int8.onnx \
    --option calibration_data_path=data/yolo_calibration.npz \
    --option quantize_mode=int8 --option calibration_method=entropy \
    --option high_precision_dtype=fp32
```

AutoCast selects mixed FP16/BF16; `keep_io_types` defaults to true. Optional `calibration_data` is a local NPZ file or directory of NPZ batches. If omitted, ModelOpt uses synthetic inputs to choose precision; use representative inputs when possible. Explicit INT8/FP8 quantization requires a local representative NPZ/NPY file, with no pickle-enabled or random calibration. Use `quantize_mode=fp8` only with compatible deployment hardware; FP8 hardware validation is deferred. BF16 has not been hardware validated either. INT8 defaults to entropy, FP8 to max calibration, with FP32 for unquantized operations. Quantization preserves original model I/O types. Both routes accept node and operation exclusion lists and `calibrate_per_node` for lower calibration memory usage. `sinapsis-convert formats --route <route>` exposes the complete typed options. Calibration data participates in the existing conversion cache identity; externally prepared artifacts can be replaced only with explicit `--policy force` or written to a new destination.

For YOLO calibration, use a separate representative image dataset and the fixture utility:

```bash
python -m sinapsis_framework_converter.testing.prepare_yolo_calibration \
    --root "$FIXTURES" --images /path/to/calibration/images --count 100
```

Packaged Agent examples [FP16 → TensorRT](src/sinapsis_framework_converter/configs/onnx_fp16_tensorrt.yaml) and [INT8 → TensorRT](src/sinapsis_framework_converter/configs/onnx_int8_tensorrt.yaml) chain the optimization Template's `FilePacket` into `ONNXTRTConverter` with `source_file_index: 0`. For a combined Agent, install both `modelopt-onnx` and the appropriate TensorRT extra in the conversion environment, subject to the CUDA/SDK constraints. Alternatively, run the stages in separate environments. Neither approach adds ModelOpt to production inference. These examples set `allow_tf32: false` for reference validation; tune it separately for deployment. Existing native TensorRT inference Templates need no changes.

To exercise the actual optimization Templates with the prepared fixtures, select `SINAPSIS_CONVERTER_TEST_ROUTE=onnx-autocast` or `onnx-modelopt-quantize` and run `tests/test_real_backends.py -k real_configured_backend`. The default test writes into a temporary directory, preserving existing model artifacts. Set `SINAPSIS_TEST_KEEP_ARTIFACTS=1` only when intentionally replacing the corresponding fixture model. Then compile with `onnx-tensorrt` and validate both packet-native TensorRT Templates using the matching `SINAPSIS_TEST_TRT_VARIANT` (`fp16` or `int8`). Detection agreement on one image is a smoke test, not a dataset-level accuracy guarantee.

## Run an Agent

The package contains `configs/` and backend-native `recipes/`. From the directory containing your models and calibration data, copy the resources into your working directory:

```python
from importlib.resources import as_file, files
from pathlib import Path
from shutil import copytree

package = files("sinapsis_framework_converter")
for name in ("configs", "recipes"):
    with as_file(package.joinpath(name)) as path:
        copytree(path, Path(name), dirs_exist_ok=True)
```

In the activated environment use the existing Sinapsis CLI:

```bash
sinx local templates show-all --names-only
sinx local templates docstring HuggingFaceModelQuantizer
sinx local jobs run configs/hf_compressed.yaml
```

### LLM Compressor

Place a trusted local Hugging Face checkpoint (Safetensors weights, config and tokenizer) at `models/qwen`. For calibration, supply `data/calibration.jsonl` with a `text` column. The included GPTQ and FP8 recipes use the upstream LLM Compressor recipe format, not a second Agent schema. Output is a compressed Hugging Face checkpoint, not GGUF.

```yaml
agent:
  name: hf_compressed
  attributes:
    description: Compress a local Hugging Face checkpoint with LLM Compressor.
templates:
- template_name: InputTemplate
  class_name: InputTemplate
  attributes: {}
- template_name: HuggingFaceModelQuantizer
  class_name: HuggingFaceModelQuantizer
  template_input: InputTemplate
  attributes:
    model_path: models/qwen
    output_path: artifacts/llm-compressed
    conversion_policy: if_missing
    conversion_args:
      recipe_path: recipes/llm_compressor/gptq_w4a16.yaml
      calibration_dataset: data/calibration.jsonl
```

### GGUF

Use `HuggingFaceGGUFConverter` to export a local checkpoint, then `GGUFModelQuantizer` to quantize it. The packaged `configs/gguf_conversion_and_quantization.yaml` chains both Templates through canonical FilePackets (source_file_index). Provision the maintained `convert_hf_to_gguf.py` script and `llama-quantize` executable from a pinned llama.cpp release outside the conversion process. Set the paths in the Agent attributes; tools are never downloaded automatically. Multimodal projection export is a separate route. The quantization-only extra has no Python ML dependencies. For exporting directly after Unsloth fine-tuning, see [sinapsis-unsloth](https://github.com/SinapsisHub/sinapsis-hub); use the existing `sinapsis-llama-cpp` integration for GGUF inference.

### Native TensorRT

`ONNXTRTConverter` compiles an ONNX graph with explicit shapes and optional optimization profiles. Precision comes from graph tensor types/quantization rather than deprecated builder precision flags. The native path uses TensorRT and CUDA Python, not Torch, CuPy or PyCUDA. `TorchTRTConverter` is a separate Dynamo backend for Torch-specific export. Production inference should use precompiled engines. GPU-specific artifacts must be built for a compatible runtime/device.

## Standalone conversion CLI

`sinapsis-convert` does **not** execute Agents or parse a competing YAML workflow format. It exposes route-specific typed options as repeated `--option name=value` arguments, accepting JSON values for structured options. Use `formats --route` for the exact option schema.

```bash
sinapsis-convert formats
sinapsis-convert formats --route hf-compressed
sinapsis-convert doctor
sinapsis-convert quantize --route hf-compressed \
  --source models/qwen --output artifacts/llm-compressed \
  --option recipe_path=recipes/llm_compressor/gptq_w4a16.yaml \
  --option calibration_dataset=data/calibration.jsonl
sinapsis-convert convert --route onnx-tensorrt \
  --source models/model.onnx --output artifacts/model.engine
sinapsis-convert inspect artifacts/model.engine
sinapsis-convert cache show artifacts/model.engine
```

`validate` supports ONNX/ORT and native TensorRT artifact validation, with optional named NPZ inputs and reference outputs. `benchmark` takes explicit NPZ inputs; measurements include runtime input/output handling. Other SDKs require their own validation tests. Native TensorRT validation delegates to the separate production runtime.

### Python API and on-demand conversion

```python
from sinapsis_framework_converter import ensure_converted

result = ensure_converted(
    "onnx-tensorrt", "models/model.onnx", "artifacts/model.engine",
    policy="if_missing",
)
print(result.path)
```

Use `require_existing` for production (checks an existing artifact's path/type without loading conversion SDKs), `if_missing` for explicit conversion-on-demand and `force` to rebuild. The cache uses source identity, route-specific parameters, tool files, environment information and GPU identity where required; it serializes writers and stages outputs. Existing unmanaged outputs are not silently overwritten with `if_missing`. Keep source files immutable during conversion. Sidecar manifests record the conversion. Templates perform the operation once for each input identity, not on every frame, and publish a FilePacket plus supplementary diagnostic metadata while returning the same DataContainer. Chaining is demonstrated by the GGUF Agent.

Inputs are trusted local artifacts. Torch routes accept current `torch.export` programs (`.pt2`), not arbitrary pickled models. Example preparation without network downloads:

```python
from pathlib import Path
import torch

Path("models").mkdir(exist_ok=True)
model = torch.nn.Linear(4, 2).eval()
program = torch.export.export(model, (torch.ones(1, 4),))
torch.export.save(program, "models/model.pt2")
```

Keras accepts a trusted `.keras` model; SavedModel is an export/deployment artifact. LLM routes require the complete supported model directory rather than a standalone Safetensors file. Model and data licences are separate from the converter licence.

## Testing conversion Agents

Use independent Python 3.13 environments for real SDK integration tests. The `tests/` directory includes pure unit tests, canonical Agent schema and Template construction checks, and one selectable real SDK integration test for every route. Install `pytest`, `pyyaml` and the relevant extra in the environment.

```bash
pytest -m 'not integration'
pytest tests/test_framework.py
SINAPSIS_CONVERTER_TEST_ROUTE=hf-compressed \
SINAPSIS_CONVERTER_FIXTURES=/absolute/path/to/local/fixtures \
pytest tests/test_real_backends.py -k real_configured_backend
```

Fixture directories must mirror the source and option paths in the corresponding packaged Agent YAML. Tests use local fixtures, not automatic model downloads. TensorFlow-to-ONNX and TensorFlow-to-Core ML are excluded until maintained compatible Python 3.13 combinations are established. Legacy TorchScript, legacy TensorRT APIs and deprecated training/inference frameworks are not supported.

## Production inference and Apple conversion

Keep `sinapsis-tensorrt`, `sinapsis-onnxruntime`, `sinapsis-coreml`, `sinapsis-coreai`, `sinapsis-openvino`, `sinapsis-mlx`, `sinapsis-litert`, `sinapsis-litert-lm` and `sinapsis-executorch` separate from model preparation. Existing `sinapsis-unsloth`, `sinapsis-llama-cpp`, `sinapsis-huggingface-transformers` and `sinapsis-vllm` remain in their own packages. TensorRT validation uses the production runtime via `validate-trt-cu12` or `validate-trt-cu13`; timing now includes host transfers.

Apple conversion SDKs use independent environments. Install `sinapsis-framework-converter[torch-coreml]` or
`sinapsis-framework-converter[hf-coreml]` with the PyTorch 2.7 series supported by Core ML Tools 9. Create
`.pt2` inputs with the same PyTorch version used for conversion; exported archives are not a portable
cross-version model format. The HF Core ML route uses Apple's TorchScript frontend with Transformers 4.x,
static representative inputs, explicit input/output names and int32 token IDs/masks. It does not accept
arbitrary TorchScript files. Core AI conversion extras use PyTorch 2.9–2.13. Use separate environments from
ONNX, Torch–TensorRT and other exporters with different PyTorch requirements. The native inference packages
do not require these compiler dependencies.

New routes: `torch-coreai`, `hf-coreml`, `hf-coreai`, `coreai-optimize`. The HF routes accept a local Safetensors checkpoint and model-ready NPZ input examples for text/image classification or encoder features. The optimizer uses upstream Core AI W4 palettization before export, not a fictitious compiled-model optimizer. Core AI is an experimental upstream beta. Stateful autoregressive HF models require architecture-specific KV-cache export (Apple coreai-models recipes / Core ML Llama implementation), not this stateless graph route. Use MLX or GGUF for local LLMs until that integration is validated. Native model configuration and tokenizer must remain available for preprocessing. See the four packaged Agent configs; use existing `sinx` for execution.

## Real pretrained model fixture preparation

The following shared fixtures deliberately cover different model families instead of using a 1.5B LLM for an image runtime or a classifier for a decoder. Prepare in a separate development environment, not in the production runtime. The fixture command is opt-in and downloads only when explicitly invoked. Pin/record the Hugging Face snapshot and native tool versions; retain the generated `model-revisions.json` alongside reference outputs.

| Fixture | Actual source | Purpose |
|---|---|---|
| qwen | `Qwen/Qwen2.5-1.5B-Instruct` | GGUF, LLM Compressor, ModelOpt, PEFT, MLX, HF exporters |
| vlm | `Qwen/Qwen2.5-VL-3B-Instruct` | Multimodal GGUF and vLLM |
| gemma | `google/gemma-3-1b-it` | LiteRT-LM (accepted model terms required) |
| distilbert | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` | Encoder/classification Apple export and ONNX dynamic quantization |
| mobile | Torchvision MobileNetV2 ImageNet V2 | Torch exported program, ONNX, Torch-TensorRT, Core ML, Core AI, LiteRT, ExecuTorch, OpenVINO |
| glassbox | Glassbox YOLO11n | Official Glassbox ONNX export → native TensorRT, ORT and OpenVINO |
| keras | Keras MobileNetV2 ImageNet | SavedModel and LiteRT, including calibration smoke |

### Preparation commands

Use `uv venv --python 3.13`, activate it, and `uv pip install 'sinapsis-framework-converter[BACKEND_EXTRA]' sinapsis-cli` with the appropriate actual extra from `sinapsis-convert formats --route ROUTE`. For downloading HF models install `huggingface-hub`; for MobileNet install compatible `torch torchvision pillow`; for Glassbox install `glassbox-yolo onnxruntime pillow` using the project's configured index if required. For Keras install the converter tensorflow extra and Pillow. For DistilBERT inputs install compatible Transformers, Torch, ONNX and ONNXScript. Use PEFT extra for adapter fixtures. Do not install all of these together.

```bash
# Run in the relevant backend development environment.
export FIXTURES=/absolute/path/to/fixtures
python -m sinapsis_framework_converter.testing.prepare_models qwen --root "$FIXTURES"
python -m sinapsis_framework_converter.testing.prepare_models support --root "$FIXTURES"
# On the vision export environment:
python -m sinapsis_framework_converter.testing.prepare_models mobile --root "$FIXTURES" --image /absolute/path/to/photo.jpg
# Add --cuda to create the CUDA exported program for Torch-TensorRT.
python -m sinapsis_framework_converter.testing.prepare_models glassbox --root "$FIXTURES" --image /absolute/path/to/photo.jpg
```

Other valid preparation commands are `vlm`, `gemma`, `distilbert`, `distilbert-inputs` (after distilbert), `keras` (requires --image) and `adapter` (after qwen). The adapter fixture has deterministic nonzero LoRA weights for a merge smoke test; not a trained model. The support corpus and Keras calibration variations are deliberately small smoke inputs, not production-quality calibration/evaluation datasets. The Glassbox public export API creates ONNX, not a documented raw PyTorch exported program. Therefore the lightweight detector path tests Glassbox→ONNX→TensorRT; direct Torch-TensorRT uses pretrained MobileNetV2 instead of guessing private Glassbox internals. The Glassbox comparison tests raw ONNX reference tensors, not decoded boxes; native predictions are saved separately.

### LLM Compressor → vLLM

With the Qwen checkpoint and support fixtures prepared and the llm-compressor extra installed, run from `$FIXTURES`:

```bash
sinapsis-convert quantize --route hf-compressed --source models/qwen --output artifacts/qwen-compressed \
  --option recipe_path=recipes/llm_compressor/gptq_w4a16.yaml --option calibration_dataset=data/calibration.jsonl
```

In a separate production environment install `sinapsis-vllm` and set `init_args.llm_model_name` in its text Agent config to the compressed directory. Use the actual vLLM generation test with `SINAPSIS_TEST_MODEL=$FIXTURES/artifacts/qwen-compressed`. Loading plus generation is a smoke gate, not proof of acceptable quantization quality. Repeat with representative held-out prompts for accuracy. GGUF uses the existing llama.cpp runtime and Unsloth retains its native training/export Templates.

### Glassbox detector → native TensorRT

```bash
sinapsis-convert convert --route onnx-tensorrt --source models/yolo11n.onnx --output artifacts/yolo11n.engine
```

Run with the appropriate `tensorrt` or `tensorrt-cu13` extra. In production install `sinapsis-tensorrt[cu12]` or `[cu13]` separately. Its real-model tests load the saved `data/yolo_inputs.npz` and `data/yolo_reference.npz` and process actual ImagePackets. Match graph names to the recorded signatures. The example image Agent explicitly casts, normalizes and rearranges content with reusable Templates. Use model-specific decoder/annotation Templates afterwards.

### Actual selected conversion test

```bash
SINAPSIS_CONVERTER_TEST_ROUTE=hf-compressed \
SINAPSIS_CONVERTER_FIXTURES=/absolute/path/to/fixtures \
SINAPSIS_TEST_KEEP_ARTIFACTS=1 \
python -m pytest tests/test_real_backends.py -k real_configured_backend -v
```

The selected test executes the actual dedicated Template and requires a resulting FilePacket pointing to the expected local artifact. Dependencies missing in a selected test are failures, not mocked success. Keep artifacts for downstream runtime tests; without the flag conversion output is temporary. This is an artifact creation gate; independently run the numerical or generation test described for each production package. The full candidate matrix is below.

## Artifact packet contract

Each conversion appends a canonical FilePacket with the local artifact path. A downstream converter can select `source_file_index` (zero-based in the container's files collection), as demonstrated by `gguf_conversion_and_quantization.yaml`. Supplementary structured diagnostics may be in generic_data; no downstream data dependency uses a generic key. A local path does not transfer weights or resolve remote storage. Move artifacts explicitly between hosts.

These are selected real-model fixtures, not executed hardware results. Each route has an opt-in integration test; downstream gates marked here must be verified on the intended SDK and device. Run only one backend environment at a time, Python 3.13+. No model weights are included.

| Template / route | Model | Preparation | Source → output | Target | Downstream acceptance |
|---|---|---|---|---|---|
| `CoreAIModelOptimizer` / `coreai-optimize` | DistilBERT SST-2 | distilbert + distilbert-inputs | `models/distilbert` → `artifacts/distilbert_w4.aimodel` | Apple Silicon / Core AI beta | palettized logits/predicted label |
| `CoreMLModelOptimizer` / `coreml-optimize` | MobileNetV2 (Torchvision ImageNet V2) | torch-coreml | `artifacts/mobilenet_v2.mlpackage` → `artifacts/mobilenet_v2_int8.mlpackage` | macOS validation | Core ML quantized logits/top-k |
| `GGUFModelQuantizer` / `gguf-quantize` | Qwen2.5-1.5B-Instruct | hf-gguf + pinned llama-quantize | `artifacts/qwen-f16.gguf` → `artifacts/qwen-q4.gguf` | CPU | llama.cpp generated response |
| `HuggingFaceBitsAndBytesQuantizer` / `hf-bitsandbytes` | Qwen2.5-1.5B-Instruct | qwen | `models/qwen` → `artifacts/qwen-bnb` | supported CUDA | Transformers generation with quantized weights |
| `HuggingFaceModelQuantizer` / `hf-compressed` | Qwen2.5-1.5B-Instruct | qwen + support | `models/qwen` → `artifacts/qwen-compressed` | CUDA | vLLM loading and generation; compressed tensor metadata |
| `HuggingFaceCoreAIConverter` / `hf-coreai` | DistilBERT SST-2 | distilbert + distilbert-inputs | `models/distilbert` → `artifacts/distilbert.aimodel` | Apple Silicon / Core AI beta | stateless logits |
| `HuggingFaceCoreMLConverter` / `hf-coreml` | DistilBERT SST-2 | distilbert + distilbert-inputs | `models/distilbert` → `artifacts/distilbert.mlpackage` | macOS validation | stateless logits with token IDs and mask |
| `HuggingFaceExecuTorchConverter` / `hf-executorch` | Qwen2.5-1.5B-Instruct | qwen | `models/qwen` → `artifacts/qwen-executorch` | CPU / mobile | upstream ExecuTorch text runner; model support gate |
| `HuggingFaceGGUFConverter` / `hf-gguf` | Qwen2.5-1.5B-Instruct | qwen + pinned llama.cpp | `models/qwen` → `artifacts/qwen-f16.gguf` | CPU | llama.cpp generation, tokenizer |
| `HuggingFaceGGUFMultimodalConverter` / `hf-gguf-mmproj` | Qwen2.5-VL-3B-Instruct | vlm + pinned llama.cpp | `models/qwen-vl` → `artifacts/qwen-vl-gguf` | CPU conversion / VLM runtime | llama.cpp multimodal generation, both GGUF artifacts |
| `HuggingFaceLiteRTConverter` / `hf-litert` | Gemma 3 1B IT | gemma (accept model terms) | `models/gemma` → `artifacts/gemma-litert` | supported LiteRT-LM host | LiteRT-LM generated response; upstream model support gate |
| `HuggingFaceModelMerger` / `hf-merge` | Qwen2.5-1.5B-Instruct | qwen + adapter | `models/qwen` → `artifacts/qwen-merged` | CPU / GPU | merged vs unmerged PEFT logits |
| `HuggingFaceMLXConverter` / `hf-mlx` | Qwen2.5-1.5B-Instruct | qwen | `models/qwen` → `artifacts/qwen-mlx-fp` | Apple Silicon | MLX generation before quantization |
| `HuggingFaceModelOptimizer` / `hf-modelopt` | Qwen2.5-1.5B-Instruct | qwen + support | `models/qwen` → `artifacts/qwen-modelopt` | CUDA (FP8 hardware for inference) | vLLM ModelOpt checkpoint generation |
| `HuggingFaceONNXConverter` / `hf-onnx` | Qwen2.5-1.5B-Instruct | qwen | `models/qwen` → `artifacts/qwen-onnx` | CPU / GPU | Optimum ONNX generation |
| `HuggingFaceOpenVINOConverter` / `hf-openvino` | Qwen2.5-1.5B-Instruct | qwen | `models/qwen` → `artifacts/qwen-openvino` | Intel / CPU | OpenVINO GenAI generation |
| `HuggingFaceORTGenAIConverter` / `hf-ort-genai` | Qwen2.5-1.5B-Instruct | qwen | `models/qwen` → `artifacts/qwen-ort-genai` | CPU | ORT GenAI generation; builder architecture gate |
| `HuggingFaceQuarkQuantizer` / `hf-quark` | Qwen2.5-1.5B-Instruct | qwen | `models/qwen` → `artifacts/qwen-quark` | supported AMD / CPU conversion | compatible runtime loading; verify model/scheme support |
| `KerasTensorFlowConverter` / `keras-savedmodel` | Keras MobileNetV2 ImageNet | keras | `models/mobilenet_v2.keras` → `artifacts/keras_saved_model` | CPU | TensorFlow SavedModel probabilities |
| `LiteRTModelOptimizer` / `litert-optimize` | Keras MobileNetV2 ImageNet | keras-savedmodel + keras calibration | `artifacts/keras_saved_model` → `artifacts/mobilenet_v2_int8.tflite` | CPU / mobile | quantized LiteRT accuracy; smoke calibration only |
| `MLXModelQuantizer` / `mlx-quantize` | Qwen2.5-1.5B-Instruct | hf-mlx | `artifacts/qwen-mlx-fp` → `artifacts/qwen-mlx-q4` | Apple Silicon | MLX generation and memory |
| `ONNXOpenVINOConverter` / `onnx-openvino` | Glassbox YOLO11n | glassbox | `models/yolo11n.onnx` → `artifacts/yolo11n_ir` | Intel / CPU | OpenVINO raw tensor parity |
| `ONNXModelOptimizer` / `onnx-optimize` | Glassbox YOLO11n | glassbox | `models/yolo11n.onnx` → `artifacts/yolo11n_optimized.onnx` | CPU | CPU ONNX Runtime raw tensor parity |
| `ONNXORTConverter` / `onnx-ort` | Glassbox YOLO11n | glassbox | `models/yolo11n.onnx` → `artifacts/yolo11n_ort` | CPU / mobile | ORT-format raw tensor parity |
| `ONNXModelQuantizer` / `onnx-quantize` | DistilBERT SST-2 | distilbert-inputs | `models/distilbert.onnx` → `artifacts/distilbert_int8.onnx` | CPU | ONNX Runtime logits and predicted label |
| `ONNXModelAutoCaster` / `onnx-autocast` | Glassbox YOLO11n | glassbox | `models/yolo11n.onnx` → `models/yolo11n_fp16.onnx` | CPU preparation / CUDA deployment | FP16 TensorRT packet detection agreement |
| `ONNXModelOptQuantizer` / `onnx-modelopt-quantize` | Glassbox YOLO11n | glassbox + separate calibration images | `models/yolo11n.onnx` → `models/yolo11n_int8.onnx` | CPU calibration / CUDA deployment | INT8 TensorRT packet detection agreement |
| `ONNXTRTConverter` / `onnx-tensorrt` | Glassbox YOLO11n | glassbox | `models/yolo11n.onnx` → `artifacts/yolo11n.engine` | CUDA | native TensorRT raw tensor vs CPU ONNX reference |
| `TensorFlowLiteRTConverter` / `tensorflow-litert` | Keras MobileNetV2 ImageNet | keras-savedmodel | `artifacts/keras_saved_model` → `artifacts/mobilenet_v2_keras.tflite` | CPU / mobile | LiteRT probabilities; inspect signature |
| `TorchCoreAIConverter` / `torch-coreai` | MobileNetV2 (Torchvision ImageNet V2) | mobile | `models/mobilenet_v2.pt2` → `artifacts/mobilenet_v2.aimodel` | Apple Silicon / Core AI beta | Core AI logits |
| `TorchCoreMLConverter` / `torch-coreml` | MobileNetV2 (Torchvision ImageNet V2) | mobile | `models/mobilenet_v2.pt2` → `artifacts/mobilenet_v2.mlpackage` | macOS validation | Core ML logits |
| `TorchExecuTorchConverter` / `torch-executorch` | MobileNetV2 (Torchvision ImageNet V2) | mobile | `models/mobilenet_v2.pt2` → `artifacts/mobilenet_v2.pte` | CPU / mobile XNNPACK | ExecuTorch logits |
| `TorchLiteRTConverter` / `torch-litert` | MobileNetV2 (Torchvision ImageNet V2) | mobile | `models/mobilenet_v2.pt2` → `artifacts/mobilenet_v2_torch.tflite` | supported LiteRT host | LiteRT logits; inspect signature |
| `TorchONNXConverter` / `torch-onnx` | MobileNetV2 (Torchvision ImageNet V2) | mobile | `models/mobilenet_v2.pt2` → `artifacts/mobilenet_v2.onnx` | CPU / CUDA | ONNX Runtime logits |
| `TorchOpenVINOConverter` / `torch-openvino` | MobileNetV2 (Torchvision ImageNet V2) | mobile | `models/mobilenet_v2.pt2` → `artifacts/mobilenet_v2_ir` | Intel / CPU | OpenVINO logits |
| `TorchTRTConverter` / `torch-tensorrt` | MobileNetV2 (Torchvision ImageNet V2) | mobile --cuda | `models/mobilenet_v2_cuda.pt2` → `artifacts/mobilenet_v2_trt.pt2` | CUDA | torch.export.load + Torch-TensorRT runtime logits |

## Validate deployment artifacts

Use the source test `tests/test_deployment_pairs.py` in the inference environment after
creating the selected artifact. It does not import the converter's SDKs. For example:

```bash
SINAPSIS_DEPLOYMENT_PAIR=onnx-tensorrt \
SINAPSIS_CONVERTER_FIXTURES=/absolute/path/to/fixtures \
python -m pytest tests/test_deployment_pairs.py -v
```

The test supports graph pairs, Torch-TensorRT, Keras SavedModel and the existing llama.cpp
Template. For LLM Compressor/ModelOpt checkpoints use the vLLM text generation test in
its own environment with `SINAPSIS_TEST_MODEL` pointing to the converted checkpoint.
For MLX and LiteRT-LM use their independent generation tests. For other generative model formats, validate with the corresponding compatible runtime. Conversion success alone is not evidence of inference correctness.

## Calibrated ExecuTorch INT8
Install `sinapsis-framework-converter[executorch-quantization]` in an independent conversion environment.
Use a trusted CPU `.pt2` program with recorded example tensors and a local NPZ containing representative
inputs. Each entry must match its example tensor's dtype and non-batch dimensions; its leading dimension
contains whole batches. Set `conversion_args.quantization: int8`, `calibration_data`, and optionally
`calibration_keys` in model input order. The supplied `configs/torch_executorch_int8.yaml`
shows the full agent. Run it via `sinx local jobs run torch_executorch_int8.yaml` and deploy the
resulting PTE with `sinapsis-executorch`. Calibration is mandatory for this INT8 route.
A tiny sample is sufficient to smoke-test conversion, not to establish deployment accuracy.

## Isolated LiteRT-LM conversion SDK

If LiteRT Torch and the Sinapsis CLI require incompatible dependencies, install the
native exporter in its own Python 3.13 environment. The agent environment only
needs the base converter package; set the explicit CLI location in the
`HuggingFaceLiteRTConverter` attributes:

```yaml
conversion_args:
  litert_executable: /absolute/path/to/litert-sdk/bin/litert-torch
```

The converter invokes this local tool, validates the emitted `.litertlm` bundle and
records the external SDK's installed package versions in conversion evidence.
Run the agent normally with `sinx local jobs run`; the runtime package belongs
in a separate inference environment.

## License

`sinapsis-framework-converter` is available under your choice of the [MIT License](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE). Model weights and third-party runtimes may be subject to separate license terms.

<h1 align="center">
<br>
<a href="https://sinapsis.tech/">
  <img
    src="https://github.com/SinapsisHub/brand-resources/blob/main/public/logo/sinapsis-logo-horizontal-dark-brand.png?raw=true"
    alt="Sinapsis"
    width="300">
</a>
<br>
Sinapsis vLLM
<br>
</h1>

<h3 align="center">Generate text, stream responses and process multimodal conversations with vLLM.</h3>

[Documentation](https://docs.sinapsis.tech/docs/latest) · [Tutorials](https://docs.sinapsis.tech/docs/latest/tutorials) · [Repository](https://github.com/SinapsisHub/sinapsis-hub) · [Issues](https://github.com/SinapsisHub/sinapsis-hub/issues) · [Discord](https://discord.gg/uuBqQqu2vS)

> **Alpha release:** Intended for evaluation and integration testing, not production deployments.

Local language model execution inside Sinapsis Agents, using the shared `sinapsis-chatbots-base` conversation contracts. This is an independently installable inference integration; no training or conversion SDK is needed beyond the native backend's own dependencies.

## Contents

- [Installation](#installation)
- [Model preparation](#model-preparation)
- [Available Templates](#available-templates)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Hardware smoke tests](#hardware-smoke-tests)
- [Troubleshooting](#troubleshooting)
- [Multimodal and server usage](#multimodal-and-server-usage)
- [License](#license)

## Installation

Python 3.13+ and Sinapsis 1.x. Target: supported CUDA Linux environment with matching vLLM/Torch native wheels. Use a dedicated environment; do not downgrade Python to satisfy an incompatible wheel.

Install the alpha distribution from PyPI:

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install --torch-backend=auto --prerelease allow 'sinapsis-vllm==1.0.0a1' \
    sinapsis-cli \
    'sinapsis-data-readers[opencv]'
```

For multimodal Agents, install the `multimodal` extra and use a vision-language checkpoint supported by vLLM.

## Model preparation

Reference model: [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). Model weights are not distributed with the package. In a separate model-preparation environment install `sinapsis-framework-converter` and `huggingface-hub`, then run:

```bash
python -m sinapsis_framework_converter.testing.prepare_models qwen --root /absolute/path/to/fixtures
```

The preparer records the Hugging Face revision. Download both Qwen2.5-1.5B-Instruct (text) and Qwen2.5-VL-3B-Instruct (multimodal) locally. Use `SINAPSIS_TEST_MODEL` for a compressed Safetensors checkpoint from LLM Compressor and `SINAPSIS_TEST_VLM_MODEL` for the vision model. No serving dependency is needed for the existing EndpointLLMCompletion clients.

## Available Templates

| Template | Configurations |
|---|---|
| `vLLMBatchTextCompletion` | `batch_text_completion.yaml` |
| `vLLMMultiModal` | `multimodal.yaml` |
| `vLLMStreamingTextCompletion` | `streaming.yaml` |
| `vLLMTextCompletion` | `structured_outputs.yaml`, `text_completion.yaml` |

All consume canonical `LLMConversationPacket`s, update responses and provider/termination metadata, and retain unrelated packets. Use existing `TextToLLMConversation` to prepare conversations from any source that emits TextPackets (PDF/OCR/audio transcription, reader or TextInput). Its `mode: single` joins text packets; `per_text_packet` makes independent requests for batch models. Streaming uses the existing framework streaming lifecycle, not a separate scheduler.

## Quick start

Place a compatible local checkpoint at `models/qwen`. Run the packaged Agent from the directory containing that checkpoint:

```bash
CFG="$(python -c 'from importlib.resources import files; print(files("sinapsis_vllm").joinpath("configs"))')"
sinx local jobs run "$CFG/text_completion.yaml"
```

Use the packaged `streaming.yaml`, `batch_text_completion.yaml`, `multimodal.yaml` or
`structured_outputs.yaml` configurations for the corresponding workflow. To customize
the model path or generation settings, copy the selected YAML into your working
directory, edit its Template attributes and run it with `sinx local jobs run agent.yaml`.

The existing TextToLLMConversation Template converts incoming TextPackets to
conversation packets. vLLM Templates consume conversations rather than defining
a source-specific text adapter.

## Configuration

`init_args.llm_model_name` selects the local model/artifact. `completion_args.max_tokens` limits generation. Inspect the packaged configs for actual backend fields; temperature/top_p/top_k are used where supported, and structured-output requests require explicit backend support. vLLM exposes engine settings for GPU memory utilization, context length, parallelism and model configuration. Use its native quantization support with compatible checkpoints.

## Hardware smoke tests

From this package's source directory after installing real backend dependencies:

```bash
uv pip install pytest pyyaml
SINAPSIS_TEST_PACKAGE=sinapsis-vllm \
SINAPSIS_TEST_FIXTURES=/absolute/path/to/fixtures \
python -m pytest tests/test_generation.py -v
```

The tests build actual TextPackets, call the existing TextToLLMConversation Template, run each configured generation mode and require nonempty responses. They are generation smoke tests, not a model-quality benchmark. A fixed prompt and model revision make results more reproducible, but different quantization and devices need not produce identical text. `SINAPSIS_TEST_OPTIONS` accepts JSON engine overrides, `SINAPSIS_TEST_MODEL` selects an alternative local artifact.

## Troubleshooting

Missing models or tokenizer files: prepare the complete checkpoint, not a single Safetensors file. Out of memory: lower context length, concurrency and generation length or use a supported quantized checkpoint. Native library errors: validate platform and package versions in a clean environment. No conversation packets: ensure TextToLLMConversation or another compatible Template runs upstream.

## Multimodal and server usage

Prepare `vlm` and `glassbox` fixtures, or supply a photo at `images/yolo/sample.png` and the vision model at `models/qwen-vl`. The `multimodal.yaml` config reads an image, appends a text prompt, and converts the TextPacket into a conversation; vLLM consumes both. The native multimodal adapter still encodes image content via its provider-specific path. The batch config produces three conversations using existing text adapters. A separate structured-output config demonstrates the native schema option; generation quality and schema adherence require real model validation. For separately hosted vLLM, use the existing endpoint Templates in `sinapsis-chatbots-base`, not a duplicate HTTP client.

## License

`sinapsis-vllm` is available under your choice of the [MIT License](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE). Model weights and third-party runtimes may be subject to separate license terms.

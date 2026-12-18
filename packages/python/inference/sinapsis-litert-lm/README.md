<h1 align="center">
<br>
<a href="https://sinapsis.tech/">
  <img
    src="https://github.com/SinapsisHub/brand-resources/blob/main/public/logo/sinapsis-logo-horizontal-dark-brand.png?raw=true"
    alt="Sinapsis"
    width="300">
</a>
<br>
Sinapsis LiteRT-LM
<br>
</h1>

<h3 align="center">Run local language models with LiteRT-LM conversation Templates.</h3>

[Documentation](https://docs.sinapsis.tech/docs/latest) · [Tutorials](https://docs.sinapsis.tech/docs/latest/tutorials) · [Repository](https://github.com/SinapsisHub/sinapsis-hub) · [Issues](https://github.com/SinapsisHub/sinapsis-hub/issues) · [Discord](https://discord.gg/uuBqQqu2vS)

> **Alpha release:** Intended for evaluation and integration testing, not production deployments.

Local language model execution inside Sinapsis Agents, using the shared `sinapsis-chatbots-base` conversation contracts. This is an independently installable inference integration; no training or conversion SDK is needed beyond the native backend's own dependencies.

## Contents

- [Installation](#installation)
- [Model preparation](#model-preparation)
- [Available Templates](#available-templates)
- [Quick start: run an Agent](#quick-start-run-an-agent)
- [Configuration](#configuration)
- [Hardware smoke tests](#hardware-smoke-tests)
- [Troubleshooting](#troubleshooting)
- [License](#license)

## Installation

Python 3.13+ and Sinapsis 1.x. Target: a supported LiteRT-LM CPU/GPU/NPU runtime environment. Use a dedicated environment; do not downgrade Python to satisfy an incompatible wheel.

Install the alpha distribution from PyPI:

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install --prerelease allow 'sinapsis-litert-lm==1.0.0a1' \
    sinapsis-cli \
    sinapsis-data-readers
```

## Model preparation

Reference model: [google/gemma-3-1b-it](https://huggingface.co/google/gemma-3-1b-it). Model weights are not distributed with the package. In a separate model-preparation environment install `sinapsis-framework-converter` and `huggingface-hub`, then run:

```bash
python -m sinapsis_framework_converter.testing.prepare_models gemma --root /absolute/path/to/fixtures
```

The preparer records the Hugging Face revision. Gemma may require accepted terms and authentication. Convert the Gemma checkpoint via converter `hf_litert.yaml`. Set llm_model_name to the actual generated `.litertlm` file (or copy that file to `models/gemma.litertlm`). Alternatively obtain a compatible published Gemma3 1B IT LiteRT-LM artifact with accepted model terms; do not rename an unrelated `.tflite` to `.litertlm`.

## Available Templates

| Template | Configurations |
|---|---|
| `LiteRTLMStreamingTextGeneration` | `litertlmstreamingtextgeneration.yaml` |
| `LiteRTLMTextGeneration` | `litertlmtextgeneration.yaml` |

All consume canonical `LLMConversationPacket`s, update responses and provider/termination metadata, and retain unrelated packets. Use existing `TextToLLMConversation` to prepare conversations from any source that emits TextPackets (PDF/OCR/audio transcription, reader or TextInput). Its `mode: single` joins text packets; `per_text_packet` makes independent requests for batch models. Streaming uses the existing framework streaming lifecycle, not a separate scheduler.

## Quick start: run an Agent

Run from the fixture directory; copy the model artifact to the location in the YAML.

The package includes runnable Agent configurations. From the directory containing the model artifact and inputs, run:

```bash
CFG="$(python -c 'from importlib.resources import files; print(files("sinapsis_litert_lm").joinpath("configs"))')"
sinx local jobs run "$CFG/litertlmtextgeneration.yaml"
```

The package also includes `litertlmstreamingtextgeneration.yaml`. To adapt the model path, input bindings, or other attributes, copy the appropriate configuration to your working directory, edit it, and run the resulting Agent:

```bash
cp "$CFG/litertlmtextgeneration.yaml" agent.yaml
sinx local jobs run agent.yaml
```

## Configuration

`init_args.llm_model_name` selects the local model/artifact. `completion_args.max_tokens` limits generation. Inspect the packaged configs for actual backend fields; temperature/top_p/top_k are used where supported, and structured-output requests require explicit backend support. For LiteRT-LM, sampling uses native artifact defaults and the backend attribute selects CPU/GPU/NPU where supported.

## Hardware smoke tests

From the package source directory with the runtime dependencies installed:

```bash
uv pip install pytest pyyaml
SINAPSIS_TEST_PACKAGE=sinapsis-litert-lm \
SINAPSIS_TEST_FIXTURES=/absolute/path/to/fixtures \
python -m pytest tests/test_generation.py -v
```

The tests build actual TextPackets, call the existing TextToLLMConversation Template, run each configured generation mode and require nonempty responses. They are generation smoke tests, not a model-quality benchmark. A fixed prompt and model revision make results more reproducible, but different quantization and devices need not produce identical text. `SINAPSIS_TEST_OPTIONS` accepts JSON engine overrides, `SINAPSIS_TEST_MODEL` selects an alternative local artifact.

## Troubleshooting

Missing models or tokenizer files: prepare the complete checkpoint, not a single Safetensors file. Out of memory: lower context length, concurrency and generation length or use a supported quantized checkpoint. Native library errors: validate platform and package versions in a clean environment. No conversation packets: ensure TextToLLMConversation or another compatible Template runs upstream.

## License

`sinapsis-litert-lm` is available under your choice of the [MIT License](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE). Model weights and third-party runtimes may be subject to separate license terms.

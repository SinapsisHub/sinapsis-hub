<h1 align="center">
<br>
<a href="https://sinapsis.tech/">
  <img
    src="https://github.com/SinapsisHub/brand-resources/blob/main/public/logo/sinapsis-logo-horizontal-dark-brand.png?raw=true"
    alt="Sinapsis"
    width="300">
</a>
<br>
Sinapsis Inference Base
<br>
</h1>

<h3 align="center">Build packet-native model inference Templates with a shared runtime lifecycle.</h3>

[Documentation](https://docs.sinapsis.tech/docs/latest) · [Tutorials](https://docs.sinapsis.tech/docs/latest/tutorials) · [Repository](https://github.com/SinapsisHub/sinapsis-hub) · [Issues](https://github.com/SinapsisHub/sinapsis-hub/issues) · [Discord](https://discord.gg/uuBqQqu2vS)

> **Alpha release:** Intended for evaluation and integration testing, not production deployments.

Small shared implementation layer for production graph inference integrations. Python 3.13+ and Sinapsis 1.x; NumPy and Pydantic only in addition to Sinapsis. It intentionally exposes no concrete inference Template: install one of `sinapsis-tensorrt`, `sinapsis-onnxruntime`, `sinapsis-coreml`, `sinapsis-coreai`, `sinapsis-openvino`, `sinapsis-litert` or `sinapsis-executorch` to run a model. LLM integrations use `sinapsis-chatbots-base`.

## Contents

- [Installation](#installation)
- [Build a custom runtime Template](#build-a-custom-runtime-template)
- [Input and output semantics](#input-and-output-semantics)
- [Extensibility and isolation](#extensibility-and-isolation)
- [Tests](#tests)
- [License](#license)

## Installation

Python 3.13+ and Sinapsis 1.x. Install from PyPI in a dedicated environment.

Install the alpha distribution from PyPI:

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install --prerelease allow 'sinapsis-inference-base==1.0.0a1'
```

## Build a custom runtime Template

`GraphInferenceBase` owns a persistent runtime, serializes accesses to it, and supports overriding three independent hooks. `load_runtime` must return an object implementing `run(inputs)` and `close()`. The internal model mappings are not an Agent data contract. `pre_process_data` reads selected canonical packet contents; `infer` invokes the runtime; `post_process_data` maps outputs onto packets or creates semantically appropriate new packets. An ordinary Template receives and returns exactly one DataContainer.

```python
from sinapsis.template import OutputTypes, UIPropertiesMetadata
from sinapsis_inference_base.base import GraphInferenceBase

class DoubleRuntime:
    def run(self, inputs):
        return {"output": inputs["images"] * 2}
    def close(self):
        pass

class DoubleInference(GraphInferenceBase):
    """Minimal numerical runtime example for preloaded arrays."""
    UIProperties = UIPropertiesMetadata(output_type=OutputTypes.MULTIMODAL, tags=["Inference"])
    def load_runtime(self):
        return DoubleRuntime()
```

Use the existing framework custom Template discovery mechanism for your own class. Concrete production integrations have their own metadata and packaged configs. `model_path` is part of the shared attribute model and is used by real backends.

## Input and output semantics

Input bindings map graph input names to packet collections (`images`, `texts`, `audios`, `time_series`) with optional fixed indices. Unindexed inputs are aligned by packet position; unequal nonempty lengths or missing required inputs fail. A fixed index broadcasts. Output bindings name graph outputs and existing packet targets, retaining packet identities. The default unnamed binding requires a sole output. Every result must be bound; use custom postprocessing when outputs create packets, annotations, or new modalities. An output packet's old annotations are retained but not reinterpreted automatically. `ImageInferenceMixin` only adds a batch axis and rearranges preprocessed HWC NumPy data.

## Extensibility and isolation

Use `sinapsis-tensor-tools` for explicit representation changes and existing split/merge Templates for branch isolation. Backend-native device buffers may be used internally; only actual supported codec representations may be transported. No hidden copy, generic-data map, arbitrary GPU pointer serialization or custom Agent execution.

## Tests

From the package source directory with Sinapsis installed, `python -m pytest tests -v` exercises named array helpers, aligned/multimodal packet processing and lifecycle. Install `sinapsis-protocol[numpy]` for the optional UDT roundtrip (the framework codec must be available). No backend SDK is required for the shared test runtime.

## Local text generation
The optional `llm` extra provides shared adapters for local text-generation runtimes.
They extend the existing Sinapsis chatbot templates and operate on `LLMConversationPacket`.
Provider metadata and observed token counts are written to the packet; unavailable counts
remain unset. Text and image packets are not repurposed as backend-specific input maps.
Individual integrations provide their own native model-loading and generation methods.

## License

`sinapsis-inference-base` is available under your choice of the [MIT License](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE).

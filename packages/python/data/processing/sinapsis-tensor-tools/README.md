<h1 align="center">
<br>
<a href="https://sinapsis.tech/">
  <img
    src="https://github.com/SinapsisHub/brand-resources/blob/main/public/logo/sinapsis-logo-horizontal-dark-brand.png?raw=true"
    alt="Sinapsis"
    width="300">
</a>
<br>
Sinapsis Tensor Tools
<br>
</h1>

<h3 align="center">Transform numerical packet contents and move tensors across compatible runtimes.</h3>

[Documentation](https://docs.sinapsis.tech/docs/latest) · [Tutorials](https://docs.sinapsis.tech/docs/latest/tutorials) · [Repository](https://github.com/SinapsisHub/sinapsis-hub) · [Issues](https://github.com/SinapsisHub/sinapsis-hub/issues) · [Discord](https://discord.gg/uuBqQqu2vS)

> **Alpha release:** Intended for evaluation and integration testing, not production deployments.

Composable numerical representation and preprocessing Templates for existing Sinapsis packets. No new tensor packet or Agent schema. Python 3.13+, Sinapsis 1.x and NumPy; Torch and OpenCV are independently optional.

## Contents

- [Installation](#installation)
- [Templates](#templates)
- [Complete Agent example](#complete-agent-example)
- [GPU interoperability and branching](#gpu-interoperability-and-branching)
- [Tests](#tests)
- [License](#license)

## Installation

Python 3.13+ and Sinapsis 1.x. Install from PyPI in a dedicated environment.

Install the alpha distribution from PyPI:

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install --prerelease allow 'sinapsis-tensor-tools==1.0.0a1' \
    sinapsis-cli \
    'sinapsis-data-readers[opencv]'
```

Install `sinapsis-tensor-tools[torch]` for Torch/DLPack interoperability or `sinapsis-tensor-tools[image]` for image resizing.

## Templates

| Template | Attributes and semantics |
|---|---|
| DLPackToTorch | copy=false; import CPU/CUDA DLPack using Torch, retain shared ownership unless copied |
| DLPackToNumPy | copy=true; CPU DLPack only, no implicit GPU offload |
| NumPyToTorch | device=cpu, copy=false; writable positive-stride input required unless copied |
| TorchToNumPy | copy=true; explicit detach and CPU transfer |
| TensorToDevice | device required, non_blocking=false; Torch payloads |
| TensorCast | dtype=float32; NumPy/Torch without device transfer |
| TensorPermute | axes required; layout change may be a view |
| TensorReshape | shape required; backend reshape semantics |
| TensorNormalize | scale=1, mean=[0], std=[1], axis=-1; (x*scale-mean)/std |
| ImageResize | height/width required, interpolation=linear; HWC unannotated images only |

The numeric Templates take `collections` (default `[images]`, configurable to `texts`, `audios`, `time_series`). Each selected packet's content changes while identity and unrelated packets remain. No implicit split or merge. Use the existing coordinate-aware transformations for annotated images; ImageResize deliberately rejects them. Use existing ImageColorConversionNumpy for BGR/RGB.

## Complete Agent example

Put a PNG file under the configured image directory.

```yaml
agent:
  name: tensorcast
  attributes:
    agent_mode: generator
templates:
- template_name: InputTemplate
  class_name: InputTemplate
  attributes: {}
- template_name: Images
  class_name: FolderImageDatasetCV2
  template_input: InputTemplate
  attributes:
    root_dir: .
    data_dir: images
    pattern: '**/*.jpg'
    shuffle_data: false
    samples_to_load: -1
    load_on_init: false
- template_name: TensorCast
  class_name: TensorCast
  template_input: Images
  attributes:
    dtype: float32
```

```python
from importlib.resources import files
from pathlib import Path

Path("agent.yaml").write_text(
    files("sinapsis_tensor_tools").joinpath("configs", "tensorcast.yaml").read_text()
)
```

```bash
sinx local jobs run agent.yaml
```

Each Template has an independent packaged config. Model testing uses the same Glassbox YOLO or MobileNet prepared image fixture (or a small synthetic numerical payload for unit tests). In a vision inference Agent, use cast/normalization/layout according to the model's actual input signature, not arbitrary defaults.

## GPU interoperability and branching

`DLPackToTorch` can consume a compatible local CUDA DLPack producer, such as the optional TensorRT device-output path. `DLPackToNumPy` rejects GPU devices: perform explicit device transfer using a supported runtime. Views can share storage. Configure copying at the point you need independent payloads; use existing SplitDataFlow/MergeDataFlow for graph branching, and verify deep copy for the particular device representation. Do not assume a raw pointer or DLPack capsule can cross UDT. Convert to a canonical codec-supported payload before crossing process boundaries.

## Tests

With actual Sinapsis installed, `python -m pytest tests -v` checks packet preservation, numerical transforms and CPU DLPack/Torch round-trip. The TensorRT package has a separate optional GPU ownership test. Metal/DLPack adapters are not provided until their interoperability is verified.

## License

`sinapsis-tensor-tools` is available under your choice of the [MIT License](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE).

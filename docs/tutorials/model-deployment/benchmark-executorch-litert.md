# Compare MobileNetV2 on ONNX Runtime, ExecuTorch and LiteRT

Compare three CPU inference runtimes using the same Torchvision MobileNetV2
ImageNet V2 weights, input tensor and 1,000-class logits. Use separate environments
for exporter/runtime stacks if their Torch or LiteRT dependencies conflict.

## Prepare the model and input

Install `sinapsis-framework-converter[torch-onnx]`, Torchvision and Pillow in
the conversion environment. Use an existing representative local RGB photograph
to create a trusted Torch export and its PyTorch reference tensors:

```bash
python -m sinapsis_framework_converter.testing.prepare_models mobile \
    --root "$FIXTURES" --image "$IMAGE"
```

The model preparer creates `models/mobilenet_v2.pt2`, `data/mobilenet_inputs.npz`,
`data/mobilenet_reference.npz` and `images/mobilenet/sample.png`. All benchmark
agents use the exact saved FP32 NCHW tensor, shape `[1,3,224,224]`.

Set the configuration directories in each environment:

```bash
CONVERTER_CFG="$(python -c 'from importlib.resources import files; print(files("sinapsis_framework_converter").joinpath("configs"))')"
CFG="$(python -c 'from importlib.resources import files; print(files("sinapsis_benchmarking").joinpath("configs"))')"
export SINAPSIS_LOG_LEVEL=WARNING
```

## Convert and benchmark ONNX and ExecuTorch

Install `sinapsis-framework-converter[executorch]`,
`sinapsis-onnxruntime[cpu]`, `sinapsis-executorch`, `sinapsis-benchmarking`,
`sinapsis-sub-agents` and `sinapsis-cli` in the relevant environments.

```bash
pushd "$FIXTURES"
sinx local jobs run "$CONVERTER_CFG/torch_onnx.yaml"
sinx local jobs run "$CONVERTER_CFG/torch_executorch.yaml"
sinx local jobs run "$CFG/mobile_onnx_cpu_verified.yaml"
sinx local jobs run "$CFG/mobile_executorch_cpu_verified.yaml"
sinx local jobs run "$CFG/compare_mobile_onnx_executorch_verified.yaml"
popd
```

## Convert and benchmark LiteRT

Install `sinapsis-framework-converter[torch-litert]` in the conversion environment
and `sinapsis-litert` in the runtime environment. Use the same exported Torch
program; the Keras MobileNetV2 model uses different weights and input
normalization and must not be substituted in these comparisons.

```bash
pushd "$FIXTURES"
sinx local jobs run "$CONVERTER_CFG/torch_litert.yaml"
popd
```

Check the signature in the deployed LiteRT version before running the agent:

```bash
pushd "$FIXTURES"
python - <<'PY'
from ai_edge_litert.compiled_model import CompiledModel, HardwareAccelerator
model = CompiledModel.from_file("artifacts/mobilenet_v2_torch.tflite", HardwareAccelerator.CPU)
print(model.get_signature_list())
PY
popd
```

The supplied example expects one input `args_0` and one output `output_0` in the
`serving_default` signature. If the installed exporter uses other names, set
`signature`, the input-binding name and output shape/dtype keys in the YAML to
match the actual signature.

```bash
pushd "$FIXTURES"
sinx local jobs run "$CFG/mobile_litert_torch_cpu_verified.yaml"
sinx local jobs run "$CFG/compare_mobile_onnx_litert_torch_verified.yaml"
popd
```

All benchmark agents perform five warmup and twenty measured calls, retain
their model runtime, replay cached input arrays into fresh packets and use
writable copies for the Torch interop path. They verify matching input
fingerprints. Each comparison records mean and tail latency, artifact footprint,
numerical error, top-1 agreement and top-k overlap. These are single-image
classification parity checks, not ImageNet validation accuracy. The float32
test should precede any low-precision conversion; use representative calibration
and labelled evaluation inputs for quantized-model quality claims.

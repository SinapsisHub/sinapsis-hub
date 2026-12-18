# Benchmark Core ML on Apple Silicon

Use the same MobileNetV2 exported program and 224×224 RGB image for all precisions. Run on a supported native macOS arm64 environment.

## 1. Conversion (development environment)

Install the framework converter's Torch/Core ML extras. With the prepared `models/mobilenet_v2.pt2`:

```bash
sinx jobs run "$CFG/convert_mobile_float32.yaml"
sinx jobs run "$CFG/convert_mobile_float16.yaml"
sinx jobs run "$CFG/convert_mobile_w8.yaml"
```

W8 here means INT8 **weight-only** compression of the FP16 ML Program, not INT8 compute throughout the graph.

## 2. Inference (runtime environment)

Install `sinapsis-coreml`, `sinapsis-benchmarking`, `sinapsis-sub-agents`, and CLI. Install data readers and tensor tools in the input-preparation environment. The prepared picture is `images/mobilenet/sample.png` (224×224); feed the identical normalized array to every model.

```bash
sinx jobs run "$CFG/prepare_mobilenet.yaml"
sinx jobs run "$CFG/mobile_coreml_float32_all.yaml"
sinx jobs run "$CFG/mobile_coreml_float16_all.yaml"
sinx jobs run "$CFG/mobile_coreml_w8_all.yaml"
sinx jobs run "$CFG/compare_coreml_fp32_fp16.yaml"
sinx jobs run "$CFG/compare_coreml_fp16_w8.yaml"
```

Check raw logit error, cosine, top-1/top-5 agreement, latency and artifact footprint. This is one-input numerical agreement — not ImageNet accuracy.

To compare compute-unit selections:

```bash
sinx jobs run "$CFG/mobile_coreml_float16_cpu_only.yaml"
sinx jobs run "$CFG/mobile_coreml_float16_cpu_and_gpu.yaml"
sinx jobs run "$CFG/compare_coreml_cpu_gpu.yaml"
```

Core ML may distribute operations across allowed units. A selection is not proof that a GPU or Neural Engine executes all operations. Check platform profiling separately.

Use the provided ML Program's declared input name and dtype; edit the inference binding if the Core ML exporter renames it. If a model requires a different numeric representation, use an explicit TensorCast before inference and document the benchmark input/scope. Do not silently compare incompatible inputs. DistilBERT conversion is covered by the converter's `hf_coreml.yaml` and a prepared token/mask fixture; a reusable tokenizer-to-two-text-packet Agent is a separate remaining integration gate.

For the already prepared DistilBERT fixture, use:

```bash
sinx jobs run "$CFG/convert_distilbert_float32.yaml"
sinx jobs run "$CFG/convert_distilbert_float16.yaml"
sinx jobs run "$CFG/distilbert_coreml_float32.yaml"
sinx jobs run "$CFG/distilbert_coreml_float16.yaml"
sinx jobs run "$CFG/compare_distilbert_coreml.yaml"
```

The two arrays are loaded as two TextPackets. The input bindings use the positional exported names `values_0` and `values_1`; verify these against the actual Core ML exported model and update the YAML if renamed. The first packet receives the classifier logits, the second remains the attention mask, and only the first is snapshotted. The timing report counts two input packets per invocation, not two independent classification requests.

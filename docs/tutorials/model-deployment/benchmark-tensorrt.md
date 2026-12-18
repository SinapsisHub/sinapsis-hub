# Compare Glassbox YOLO on ONNX Runtime and TensorRT

This tutorial uses the same YOLO11 raw graph convention for all engines. Use your saved Glassbox ONNX model and compile FP32, FP16 and explicitly quantized INT8 engines with the installed `sinapsis-framework-converter` agents. Use each backend's current precision options; an INT8 filename does not make a floating-point engine INT8.

## 1. Prepare the shared input once

Use the fixture working directory containing:

- `models/yolo11n.onnx`
- `artifacts/yolo11n_fp32.engine`, `yolo11n_fp16.engine`, `yolo11n_int8.engine`
- `images/yolo/sample.png`: an already prepared 640 × 640 model-input RGB image (same letterbox/resize as model training or export).

Use your actual artifact paths in the supplied YAMLs. Model export and quantization remain separate conversion agents; do not compile engines inside a timing loop.

Install `sinapsis-benchmarking`, `sinapsis-sub-agents`, `sinapsis-cli`, `sinapsis-data-readers`, `sinapsis-tensor-tools` in the preparation environment. The provided prepare_yolo Agent reads the already sized image (the CV2 folder reader returns RGB in the source version reviewed), casts, scales, permutes to NCHW, adds the batch axis, and writes one numeric packet snapshot. No extra BGR → RGB conversion or hidden resize.

```bash
uv run sinx local jobs run "$CFG/prepare_yolo.yaml"
```

## 2. Run inference benchmarks

In the ONNX Runtime environment (with `sinapsis-onnxruntime`), run:

```bash
sinx jobs run "$CFG/yolo_onnx_cpu.yaml"
```

In the TensorRT runtime environment (with the correct CUDA extra), run:

```bash
sinx jobs run "$CFG/yolo_trt_fp32.yaml"
sinx jobs run "$CFG/yolo_trt_fp16.yaml"
sinx jobs run "$CFG/yolo_trt_int8.yaml"
```

Each Agent uses the same saved input, performs five warmup and twenty measured invocations, and writes a timing JSON and final output NPZ. The inference engine is loaded by the normal runtime Template, not the benchmark package. The model footprint is included. Set CFG to the installed configuration directory in each environment or use the same absolute path to the included YAMLs.

## 3. Compare performance and agreement

```bash
sinx jobs run "$CFG/compare_yolo_onnx_trt_fp32.yaml"
sinx jobs run "$CFG/compare_yolo_fp32_fp16.yaml"
sinx jobs run "$CFG/compare_yolo_fp16_int8.yaml"
```

The comparison reports show speedup, model size, raw output error, reference/candidate detections, class-aware agreement precision/recall, IoU and confidence drift. Quantized outputs need not pass elementwise allclose. These are reference agreement metrics for a smoke input, not mAP; use a labelled validation dataset for actual accuracy.

## 4. Optional: GPU residency

With the existing TensorRT device-interop extra, matching cuda-bindings and `sinapsis-tensor-tools[torch]` in the environment:

```bash
sinx jobs run "$CFG/yolo_trt_fp16_cpu_cpu.yaml"
sinx jobs run "$CFG/yolo_trt_fp16_cpu_gpu.yaml"
sinx jobs run "$CFG/yolo_trt_fp16_gpu_gpu.yaml"
sinx jobs run "$CFG/compare_yolo_trt_fp16_cpu_gpu.yaml"
sinx jobs run "$CFG/compare_yolo_trt_fp16_gpu_gpu.yaml"
```

GPU input movement is a separate NumPyToTorch → TensorToDevice graph edge before the timer. Runtime output residency is controlled by TensorRTInference.offload_to_numpy. All three measurements explicitly fence CUDA; the GPU-resident case does not copy content to the CPU to fingerprint it. Its comparison is explicitly declared-workload rather than verified-content matching. To use a device result in a CPU postprocessor, insert DLPackToTorch → TorchToNumPy after the measured segment. Use the framework's SplitDataFlow with deep copy and MergeDataFlow for independent downstream branches when needed.

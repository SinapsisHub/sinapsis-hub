# Compare ONNX Runtime and OpenVINO on CPU

Compare the original Glassbox YOLO11n ONNX graph, an offline-optimized ONNX graph,
an ORT-format graph and OpenVINO IR using the same prepared image and existing
Sinapsis inference templates.

## Prerequisites

Install `sinapsis-framework-converter[onnxruntime,openvino]`, `sinapsis-onnxruntime[cpu]`,
`sinapsis-openvino`, `sinapsis-benchmarking`, `sinapsis-sub-agents` and `sinapsis-cli`
from PyPI in a Python 3.13+ CPU environment. Do not install the CPU and CUDA ONNX
Runtime wheels together. Use the same CPU runtime version for conversion and inference
of optimized/ORT-format artifacts. This example uses the current host CPU; results
may differ across CPU architectures and SDK versions.

Run from the fixture directory containing the exported single-output Glassbox
`models/yolo11n.onnx` graph (input `images`, NCHW float32) and the
`data/yolo_benchmark_input.npz` snapshot from the `prepare_yolo.yaml` agent. If
your export uses a different input name, update the benchmark input bindings.

```bash
CONVERTER_CFG="$(python -c 'from importlib.resources import files; print(files("sinapsis_framework_converter").joinpath("configs"))')"
CFG="$(python -c 'from importlib.resources import files; print(files("sinapsis_benchmarking").joinpath("configs"))')"
export SINAPSIS_LOG_LEVEL=WARNING
```

## Convert the graph

```bash
for job in onnx_optimize onnx_ort onnx_openvino; do
    sinx local jobs run "$CONVERTER_CFG/$job.yaml" || break
done
```

The converter produces `artifacts/yolo11n_optimized.onnx`, the ORT-format artifact
and operator configuration under `artifacts/yolo11n_ort/`, and OpenVINO
`artifacts/yolo11n_ir/model.xml` with its corresponding weights file. The
default fixed ORT conversion is expected to produce `yolo11n.ort`; check the
generated filename and edit the ORT benchmark config if necessary.
The default OpenVINO conversion compresses weights to FP16; this is not a
guarantee of FP16 arithmetic at runtime. For uncompressed weights, set
`compress_to_fp16: false` in a separate conversion config with a new output path.

## Run and compare

```bash
for variant in onnx onnx_optimized ort openvino; do
    sinx local jobs run "$CFG/yolo_${variant}_cpu_verified.yaml" || break
done

for variant in onnx_optimized onnx_ort onnx_openvino; do
    sinx local jobs run "$CFG/compare_yolo_${variant}_verified.yaml" || break
done
```

All four inference agents replay immutable cached NumPy content in fresh packets,
retain the runtime across five warmup and twenty measured invocations, and
fingerprint the input before each timed interval. The comparison agents match
verified workloads, report artifact footprint and steady-state wall-clock latency,
and compare raw detector outputs and class-aware detection agreement against the
original ONNX model. OpenVINO footprint includes both XML and weights in its
artifact directory.

The original ONNX session can also optimize the graph when loading it; offline
optimization is not a guarantee of steady-state speedup. The comparison does not
time model loading or measure complete pipeline throughput. Single-image detection
agreement is a smoke test, not validation-set mAP. Run a labelled evaluation
workload for claims about accuracy.

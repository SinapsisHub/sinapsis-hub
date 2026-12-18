# Benchmark an inference Agent

Use Sinapsis itself to measure and compare deployment configurations. A benchmark takes the same packet inputs through the same graph; only the model or device configuration changes.

## 1. Install the evaluator

```bash
uv add sinapsis-benchmarking sinapsis-sub-agents sinapsis-cli
CFG=.venv/lib/python3.13/site-packages/sinapsis_benchmarking/configs
uv run sinx local jobs run "$CFG/benchmark_smoke.yaml"
```

Use the local package path before release. The smoke Agent has no model or GPU dependencies. It creates `reports/smoke.timing.json` with two measured invocations. If this fails, check the Sinapsis version and ForLoop contract before installing accelerator SDKs.

## 2. Add measurements to an existing Agent

Name the instances `BenchmarkStart` and `BenchmarkEnd` (or use descriptive suffixes for multiple benchmark branches). Their scalar metadata is stored under their configured instance names; downstream template references must match exactly.

Place BenchmarkStart immediately before the segment to measure and BenchmarkEnd after it. Use ForLoop (a sub-agent with a fresh source on each iteration), or the generator mode of your existing reader. Set warmup + runs to the number of invocations. Keep the model loaded across invocations.

```mermaid
flowchart LR
    R["Reader"] --> P["Preprocess"] --> S["BenchmarkStart"] --> I["Inference"] --> E["BenchmarkEnd"] --> W["Snapshot"]
```

Example: 5 warmups, 20 measured runs, label `candidate`, workload ID `my-image-v1`. BenchmarkEnd reports average, median, p95 latency, items/second and optional model footprint. An optional PacketArraySnapshot stores raw output of the last measured invocation. Both reports are FilePackets.

## 3. Compare runs

Use BenchmarkComparison with the reference and candidate timing reports and PacketArrayComparison with the output snapshots. Run each backend in its own environment when SDK dependencies conflict. The comparison Agent is CPU-only, does not load the models and rejects different measured input fingerprints. The report describes performance, not a statistical confidence interval.

- [Glassbox YOLO: TensorRT and ONNX](benchmark-tensorrt.md)
- [Core ML: precision and compute units](benchmark-coreml.md)
- [Qwen: GGUF, vLLM and MLX](benchmark-llms.md)

Timing is an observable part of the Agent, not a new inference API. Existing packet types, preprocessing templates, conversion templates, and explicit split/merge semantics remain unchanged.

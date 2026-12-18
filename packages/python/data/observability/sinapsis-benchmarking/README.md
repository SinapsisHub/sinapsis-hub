<h1 align="center">
<br>
<a href="https://sinapsis.tech/">
  <img
    src="https://github.com/SinapsisHub/brand-resources/blob/main/public/logo/sinapsis-logo-horizontal-dark-brand.png?raw=true"
    alt="Sinapsis"
    width="300">
</a>
<br>
Sinapsis Benchmarking
<br>
</h1>

<h3 align="center">Measure Agent latency, throughput, model footprint and numerical agreement.</h3>

[Documentation](https://docs.sinapsis.tech/docs/latest) · [Tutorials](https://docs.sinapsis.tech/docs/latest/tutorials) · [Repository](https://github.com/SinapsisHub/sinapsis-hub) · [Issues](https://github.com/SinapsisHub/sinapsis-hub/issues) · [Discord](https://discord.gg/uuBqQqu2vS)

> **Alpha release:** Intended for evaluation and integration testing, not production deployments.

Measure a real Sinapsis Agent rather than write a separate Python benchmark for every backend. Run identical inputs against different model formats, collect warm latency and artifact footprint, and compare saved numerical outputs. Benchmarking is an optional **development/evaluation** package; production inference packages do not depend on it.

## Contents

- [Installation](#installation)
- [Templates](#templates)
- [How to compose a benchmark](#how-to-compose-a-benchmark)
- [In-memory fixture replay](#in-memory-fixture-replay)
- [Reproducibility](#reproducibility)
- [Example workflows](#example-workflows)
- [Validation](#validation)
- [License](#license)

## Installation

Python 3.13+ and Sinapsis 1.x. Install from PyPI in a dedicated environment.

Install the alpha distribution from PyPI:

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install --prerelease allow 'sinapsis-benchmarking==1.0.0a1' \
    sinapsis-cli \
    sinapsis-sub-agents
```

Install each inference backend in its own environment when SDKs conflict. The optional
`cuda` extra enables explicit CUDA fences. The package includes runnable Agent configurations:

```bash
CFG="$(python -c 'from importlib.resources import files; print(files("sinapsis_benchmarking").joinpath("configs"))')"
sinx local jobs run "$CFG/benchmark_smoke.yaml"
```

The no-model smoke Agent checks the ForLoop timing lifecycle, excluding warmup from the report.

## Templates

| Template | Contract |
|---|---|
| `BenchmarkStart` | Select and count an existing packet collection, optionally fingerprint numeric CPU arrays or prompt strings, optionally fence an accelerator, record a local monotonic timing marker. |
| `BenchmarkEnd` | Finish the same interval, discard warmup, accumulate a declared number of calls; emit a JSON FilePacket once complete. For LLMs, consume native packet usage, latency and TTFT when present. |
| `BenchmarkComparison` | Read two matching timing reports; compare mean, median, p95, workload throughput and artifact footprint. Reject different input fingerprints, counts and workload IDs. |
| `NumpyArrayPacketInput` | Read trusted NPY/NPZ fixture files or replay cached arrays into new numeric ImagePackets or TextPackets. File entry names are not a runtime graph payload. |
| `PacketArraySnapshot` | Persist real CPU numerical packet outputs to an NPZ FilePacket. Can capture only the last measured invocation of a benchmark. |
| `PacketArrayComparison` | Compare two matched snapshots: numerical error, cosine, optional classification top-k or class-aware YOLO11 detection agreement. |
| `LlamaCppBenchmark` | Run an explicitly supplied native llama-bench binary, validate native workload and requested backend, save PP/TG/PG raw data and derived metrics. |
| `VLLMNativeBenchmark` | Run the active environment's official vLLM benchmark utility with typed latency or random-throughput settings; retain native JSON. |
| `NativeBenchmarkComparison` | Compare identical native benchmark protocols, tool versions and workload settings. |

For development-only evaluation, see the companion `sinapsis-lm-eval` package and its vLLM and GGUF quality evaluation agents.

## How to compose a benchmark

```mermaid
flowchart LR
    Input --> Reader["Read fresh packet(s)"]
    Reader --> Prep["Preprocess / optional device transfer"]
    Prep --> Start["BenchmarkStart"]
    Start --> Infer["Existing inference template"]
    Infer --> End["BenchmarkEnd"]
    End --> Snapshot["PacketArraySnapshot (optional)"]
```

Run once per sample with a generator Agent, or repeat the sub-agent with the existing **ForLoop** template. Do not add a second execution scheduler inside a timing template. Repeat a fixture source such as `NumpyArrayPacketInput` (or `TextInput → TextToLLMConversation`) inside ForLoop with `reuse_container: false`. Set the loop's iteration count to **warmup + runs**. The measured model instance must stay resident across the loop. Don't place model conversion within the timed loop.

Minimal agent (the packaged smoke version is equivalent):

```yaml
agent:
  name: benchmark_smoke
templates:
  - template_name: Input
    class_name: InputTemplate
    attributes: {}
  - template_name: Repeat
    class_name: ForLoop
    template_input: Input
    attributes:
      num_iterations: 3
      reuse_container: false
      agent_definition:
        agent:
          name: smoke_iteration
        templates:
          - template_name: Input
            class_name: InputTemplate
            attributes: {}
          - template_name: Read
            class_name: HelloWorld
            template_input: Input
            attributes:
              display_text: benchmark smoke input
          - template_name: BenchmarkStart
            class_name: BenchmarkStart
            template_input: Read
            attributes:
              collection: texts
              expected_items: 1
          - template_name: BenchmarkEnd
            class_name: BenchmarkEnd
            template_input: BenchmarkStart
            attributes:
              start_template: BenchmarkStart
              label: smoke
              scope: empty_interval
              workload_id: smoke
              warmup: 1
              runs: 2
              output_path: reports/smoke.timing.json
```

Replace the empty interval with any inference or pipeline segment. `expected_items` catches unintentionally accumulated input packets. `BenchmarkEnd` leaves model tensors and unrelated packets unchanged, consumes the local scalar timing marker, and emits a FilePacket only after the configured number of calls. A generator that finishes early does not emit a successful final report. Existing reports are not overwritten unless explicitly permitted.

Use descriptive instance names: `BenchmarkStart` and `BenchmarkEnd` for a single pair; suffix them (e.g. `BenchmarkStart_ONNX`, `BenchmarkEnd_ONNX`) when a graph contains multiple pairs. The generic_data key is exactly the producer's instance name (`template_name`), never an independent alias or a hardcoded class key. References in `start_template` and `benchmark_template` must match the configured producer instance.

For separate hardware or dependency environments, run each agent separately and compare the JSON/NPZ FilePackets (or local paths) in a CPU-only comparison job. Do not assume GPU engines can be loaded concurrently just because the graph can branch. Within one agent, use the framework's SplitDataFlow/MergeDataFlow and appropriate deep copy if both model branches mutate the same inputs; use separate names for the timing markers and artifacts. Never pass model tensors through generic_data.

## In-memory fixture replay

For steady-state latency, repeatedly loading a large NPZ file can leave the accelerator idle between
measurements even when file I/O is outside the timed interval. Configure the existing
`NumpyArrayPacketInput` template to load the fixture once:

```yaml
- template_name: Read
  class_name: NumpyArrayPacketInput
  template_input: Input
  attributes:
    cache_arrays: true
    copy_on_read: false
    sources:
      - path: data/yolo_benchmark_input.npz
        key: packet_000000
        collection: images
```

Each execution still creates new packets. With caching enabled, the source retains one immutable
array per configured entry until reset, shutdown, or a change to the source paths/keys. Changes to
file contents are deliberately not observed until the cache is reset.
Set `copy_on_read: true` (the default) when downstream processing mutates arrays in place.
With `copy_on_read: false`, cached arrays are read-only; replacing packet content is still allowed.
Without caching, the default behaviour reloads files every time.

`BenchmarkStart.fingerprint` remains enabled by default for verified input comparisons. For
latency-only replay of a known fixed fixture, set `fingerprint: false` explicitly to avoid
rehashing the input on every iteration. This does not verify content equality:
comparisons require `allow_unverified_workload: true`, identical timing scopes, and a known
matching workload. Keep the fingerprint-enabled workflow for numerical/accuracy comparisons.

With the prepared YOLO fixture, FP16 TensorRT engine, and required runtime installed, run the
packaged latency-only replay Agent from the fixture directory:

```bash
sinx local jobs run "$CFG/yolo_trt_fp16_replay.yaml"
```

The replay Agent writes distinct report/snapshot paths and uses the
`host_output_inference_replay` scope. Its measured intervals exclude input replay, report
generation, and other work outside `BenchmarkStart` / `BenchmarkEnd`; they do not represent
complete pipeline throughput. Use a separate scope to measure the whole pipeline.

## Reproducibility

- `workload_id` describes the fixed input, prompt, generation settings and timing scope. CPU input content is additionally fingerprinted; matching outputs requires matching the final captured input, not merely an equal array shape. Fingerprints cover selected packet contents and a conversation's current prompt/system prompt, not hidden history or external context. Declare any additional inputs/configuration explicitly.
- For GPU-native tensors, `fingerprint: false` prevents hidden offloading. Comparison then requires explicit `allow_unverified_workload: true`. The report distinguishes this from verified identical CPU content.
- `sync: none` is appropriate for host-blocking inference; `cuda`, `torch_cuda`, and `torch_mps` explicitly fence the appropriate device outside the start timestamp and before the stop timestamp. Fences are local-process only. Use identical scopes and policies for like-for-like comparisons; a changed device policy is reported, not silently normalized.
- Agent wall-clock latency includes the selected Template graph, not the isolated GPU kernel time. Model loading is excluded if the warmups really initialized the persistent runtime. No implicit batching, hidden copies, forced synchronization or model import occurs in the comparison templates.
- `items_per_second` counts packets, not tokens or a model-internal batch dimension. For completed LLM packets, total generated tokens divided by the sum of measured intervals is workload output throughput, not concurrent serving throughput. TTFT is reported only if the runtime populated it. MLX versions without usage telemetry report latency without inventing token counts.
- Native llama-bench and vLLM latency/throughput are distinct protocols; do not compare their metrics as if they were the same. Native tool invocation is explicit and typed, without shell expressions or arbitrary arguments.
- Array/YOLO agreement is a smoke check on the final captured output, **not** a dataset accuracy guarantee. Class-aware greedy IoU matching of raw YOLO11 `[1,4+C,N]` boxes in model-input pixels is reference agreement, not COCO mAP. Use a task validation agent and annotated dataset for quality guarantees. Numerical allclose is diagnostic, especially for quantized models.
- Model footprint is the logical sum of local file sizes, not measured VRAM or accelerator placement. Reported device selection is not proof that all operations executed on that accelerator. Record hardware/runtime versions with study results.

## Example workflows

See the included tutorial files for TensorRT/ONNX, Core ML, and LLM benchmarks. Configs use paths relative to the fixture working directory and do not download models implicitly. Edit model/artifact paths and inference attributes to match the installed version and hardware before running. Existing converter examples remain the canonical source for conversion arguments.

## Validation

```bash
python -m pytest tests/test_evidence.py
python -m pytest tests/test_framework.py
```

The first tests pure metrics, atomic persistence, numerical parity and input matching. The second requires real Sinapsis and its sub-agent package, including the no-model ForLoop contract. Production backend and hardware jobs are opt-in and require their actual artifacts.

## Saving generated responses
Attach `LLMConversationSnapshot` to a text-generation template or `BenchmarkEnd`.
Set `output_path` to a JSON file; optionally set `benchmark_template` to the
BenchmarkEnd instance name to save the final run only. The snapshot includes the
prompt, nonempty response, provider, usage and termination metadata when available.
This is release smoke evidence, not a semantic quality metric.

## License

`sinapsis-benchmarking` is available under your choice of the [MIT License](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE).

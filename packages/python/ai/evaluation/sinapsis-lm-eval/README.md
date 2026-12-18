<h1 align="center">
<br>
<a href="https://sinapsis.tech/">
  <img
    src="https://github.com/SinapsisHub/brand-resources/blob/main/public/logo/sinapsis-logo-horizontal-dark-brand.png?raw=true"
    alt="Sinapsis"
    width="300">
</a>
<br>
Sinapsis LM Eval
<br>
</h1>

<h3 align="center">Evaluate and compare language-model checkpoints with reproducible Sinapsis Agents.</h3>

[Documentation](https://docs.sinapsis.tech/docs/latest) · [Tutorials](https://docs.sinapsis.tech/docs/latest/tutorials) · [Repository](https://github.com/SinapsisHub/sinapsis-hub) · [Issues](https://github.com/SinapsisHub/sinapsis-hub/issues) · [Discord](https://discord.gg/uuBqQqu2vS)

> **Alpha release:** Intended for evaluation and integration testing, not production deployments.

Evaluate language-model checkpoints through [Sinapsis](https://sinapsis.tech)
Agents using [EleutherAI's LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness).
Compare a full-precision Hugging Face checkpoint with an independently converted
or quantized checkpoint on standard held-out tasks. No custom evaluation runner
or CLI is required.

This package targets **Sinapsis 1.x / Python 3.13**, using the harness's
native **vLLM** model adapter. It supports generation-based and log-likelihood
tasks, not only open-ended chat responses. The evaluation package is independent
of the model conversion and production chatbot packages.

## Contents

- [Installation](#installation)
- [Quick start: Qwen original vs W4A16](#quick-start-qwen-original-vs-w4a16)
- [Templates](#templates)
- [Testing an evaluation Agent](#testing-an-evaluation-agent)
- [Native GGUF evaluation (separate environment)](#native-gguf-evaluation-separate-environment)
- [License](#license)

## Installation

Python 3.13+ and Sinapsis 1.x. Install from PyPI in a dedicated environment.

Install the alpha distribution from PyPI:

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install --torch-backend=auto --prerelease allow 'sinapsis-lm-eval[vllm,cli]==1.0.0a1'
```

For report comparison without a model runtime, install `sinapsis-lm-eval[cli]==1.0.0a1`. Use the vLLM installation guide to select the wheel compatible with your GPU driver. The vLLM extra pins the harness task implementation so score comparisons retain consistent metric definitions. Keep GGUF evaluation in a separate environment.

## Quick start: Qwen original vs W4A16

The example uses the same local checkpoint layout as the framework converter's
Qwen test fixtures:

```text
$FIXTURES/
├── models/
│   └── qwen/                 # Original Qwen2.5-1.5B-Instruct HF checkpoint
└── artifacts/
    └── qwen-compressed/      # GPTQ W4A16, compressed-tensors HF checkpoint
```

If you have only the original model, you can still run the original Agent by
itself. To obtain it, for example, use the Hugging Face CLI installed by the
evaluation stack: `hf download Qwen/Qwen2.5-1.5B-Instruct --revision <commit> --local-dir models/qwen`
(replace `<commit>` with your chosen model revision and record it).
Use your own converter to produce the candidate checkpoint from that same
revision. Both directories must include their tokenizer and model config, with
compatible tokenizer vocabulary, chat template and special token IDs. No
conversion or checkpoint mutation is performed by this package.

Run from the fixtures root; the packaged Agent paths are relative to the
working directory. Find configs from the installed package, so a repository
clone is not required:

```bash
CONFIGS="$(python -c 'from importlib.resources import files; print(files("sinapsis_lm_eval").joinpath("configs"))')"
cd "$FIXTURES"
```

If `sinx` already uses the `local` profile, run the smoke Agents:

```bash
sinx jobs run "$CONFIGS/qwen_original_smoke.yaml"
sinx jobs run "$CONFIGS/qwen_w4a16_smoke.yaml"
sinx jobs run "$CONFIGS/qwen_compare_smoke.yaml"
```

Use `sinx local jobs run` to explicitly select the local profile.

The smoke agents evaluate 20 examples from each task. This checks model
loading, harness task availability, score extraction, sample identity and
checkpoint comparison. **Do not use the smoke scores as final accuracy claims.**
The first run may download publicly available benchmark datasets and task
resources into the backend caches. Allow network access for those downloads
or pre-populate the caches on a connected machine. Only use trusted local
checkpoints and the harness's built-in tasks; remote model code and unsafe
task execution are disabled.

After the smoke tests succeed, run the complete held-out splits:

```bash
sinx jobs run "$CONFIGS/qwen_original_full.yaml"
sinx jobs run "$CONFIGS/qwen_w4a16_full.yaml"
sinx jobs run "$CONFIGS/qwen_compare_full.yaml"
```

Each evaluation job launches one model only; process exit releases GPU resources
before the next job. Full evaluation can take considerably longer than the
latency benchmark. vLLM progress is logged by the harness. Cancel the job with
the normal local CLI/process cancellation mechanism. An unsuccessful evaluation
does not publish a new report. Use distinct output paths or explicitly set
`overwrite: true` to rerun. Existing outputs are protected by default.

### Outputs

The same paths are used by every shipped Agent:

```text
$FIXTURES/benchmarks/lm-eval/
├── smoke/
│   ├── original.json
│   ├── w4a16.json
│   └── comparison.json
└── full/
    ├── original.json
    ├── w4a16.json
    └── comparison.json
```

Each evaluation report records:
- model directory, harness and vLLM versions, execution time, evaluation and
  runtime settings;
- native task versions, actual few-shot counts and evaluated example counts;
- native scores with filter names, standard errors if available, and whether
  higher or lower is better;
- a stable fingerprint of the document, prompt, target and filter hashes from
  the harness's logged samples.

The comparator checks matching versions, settings, task and metric sets, actual
few-shot counts, sample counts and fingerprints before calculating deltas.
It prints the score comparison in the standard Agent log and publishes
`comparison.json` as a FilePacket. A row's `delta` is **candidate minus reference**
in the metric's native units; e.g. an accuracy delta of -0.02 is a two-percentage-
point loss. Standard errors are descriptive per model, not a paired significance
test. No automatic quality-release gate or arbitrary aggregate score is applied.
Individual generated answers are not stored in the compact report.

### Benchmarks

| Task | What it measures | Metric interpretation |
| --- | --- | --- |
| `gsm8k` | Grade-school mathematical reasoning | Harness exact-match filters |
| `arc_easy` | Multiple-choice science question answering | Accuracy and normalized accuracy; native likelihood scoring |
| `ifeval` | Verifiable instruction following | Native strict/loose prompt- and instruction-level scores |

The supplied examples use zero-shot, the model's chat template, default task
generation options, fixed seed, BF16 activations, 4,096-token maximum context,
16 concurrent sequences and a 50% GPU memory budget. This is a controlled
checkpoint comparison, not a claim to reproduce a specific external leaderboard.
Check for prompt truncation warnings on longer tasks; if necessary increase
`max_model_len` for **both** variants and rerun. The harness decides task
specific scoring/filtering and generation behavior.

## Templates

### LMEvalVLLM

**Data flow:** `DataContainer → LMEvalVLLM → same DataContainer + FilePacket(report)`

Evaluation is a standalone domain operation performed through
`lm_eval.simple_evaluate()` rather than implementing a second inference loop
or reimplementing scoring metrics. The native harness asks vLLM for generation
and token log likelihoods, which are not interchangeable with a chat-only
LLMConversationPacket. The package does not depend on or change the existing
Sinapsis vLLM chatbot interface.

Input is a local saved HF checkpoint path, either configured directly or
provided in an upstream FilePacket. For example, in an existing converter
Agent replace `model_path` with `source_file_index: 0` (select the actual output
packet index in your graph). The usual Agent split/merge Templates are still the
only graph branching mechanisms. No generic_data handoff or custom transport
is used.

| Attribute | Default / meaning |
| --- | --- |
| `model_path`, `source_file_index` | Exactly one required; a local model directory or zero-based FilePacket index |
| `tasks` | `[gsm8k, arc_easy, ifeval]`; concrete built-in task names (groups not supported in v0.1) |
| `output_path` | Required destination for the JSON report |
| `limit` | `null` for full splits, positive integer for smoke/trial runs |
| `num_fewshot` | 0; `null` keeps task defaults |
| `apply_chat_template` | true |
| `fewshot_as_multiturn` | false; requires chat templating when true |
| `dtype` | auto; supported: auto, float16, bfloat16, float32 |
| `max_model_len` | 4096 tokens |
| `seed` | 0 for all harness RNGs and vLLM |
| `bootstrap_iters` | 1000; zero skips native stderr calculation |
| `generation_kwargs` | Empty; use task defaults, or supply explicit scalar overrides |
| `vllm.gpu_memory_utilization` | 0.5; fraction of total GPU memory |
| `vllm.max_num_seqs` | 16 |
| `vllm.max_num_batched_tokens` | 2048 |
| `vllm.tensor_parallel_size` | 1 |
| `vllm.enforce_eager` | false; use true on both variants if graph capture causes OOM |
| `vllm.batch_size` | 16 |
| `overwrite` | false |

Minimal standalone Agent:

```yaml
agent:
  name: evaluate_qwen
  attributes:
    description: Evaluate a local language model on held-out tasks.
templates:
  - template_name: InputTemplate
    class_name: InputTemplate
    attributes: {}
  - template_name: Evaluate
    class_name: LMEvalVLLM
    template_input: InputTemplate
    attributes:
      model_path: models/qwen
      tasks: [gsm8k, arc_easy, ifeval]
      limit: 20
      output_path: benchmarks/lm-eval/smoke/original.json
      dtype: bfloat16
```

Run with `sinx jobs run evaluate.yaml` under a local profile. The same
DataContainer is returned, all input packets are preserved, and one report
FilePacket is appended on success. An empty DataContainer is valid when the
model path is explicitly configured. Missing/invalid sources are errors.
The output path is local: remote execution requires reachable artifact
locations. One invocation is one evaluation; no cached checkpoint/model state
is shared across containers. Use single-execution Agents with distinct report
destinations, not continuous stream mode. The harness owns GPU resources during
evaluation.

### LMEvalComparison

**Data flow:** `DataContainer → LMEvalComparison → same DataContainer + FilePacket(comparison)`

This CPU-only Template consumes a pair of previously saved reports. It supports
either two explicit configured paths or two input FilePacket indices. It
rejects mixing source modes, overwriting source reports, missing reports,
non-matching evaluation evidence or incompatible report schema versions.

```yaml
agent:
  name: compare_qwen
  attributes:
    description: Compare the matched BF16 and W4A16 quality reports.
templates:
  - template_name: InputTemplate
    class_name: InputTemplate
    attributes: {}
  - template_name: Compare
    class_name: LMEvalComparison
    template_input: InputTemplate
    attributes:
      reference_path: benchmarks/lm-eval/smoke/original.json
      candidate_path: benchmarks/lm-eval/smoke/w4a16.json
      output_path: benchmarks/lm-eval/smoke/comparison.json
```

For packet inputs replace the configured paths with `reference_file_index`
and `candidate_file_index`. The comparison preserves every input packet and
appends its own report. Its `overwrite` option defaults to false.

## Testing an evaluation Agent

To run the package tests from the source repository using the installed distribution:

```bash
uv pip install pytest pyyaml
python -m pytest tests -m "not integration" -q
sinx local templates docstring LMEvalVLLM
sinx local templates example-config LMEvalComparison
```

The default tests include pure native-result evidence tests, real framework
schema and packet checks with a fake costly evaluation boundary, and a real
CPU comparison Agent. The optional real backend smoke uses a real checkpoint:

```bash
SINAPSIS_LM_EVAL_MODEL="$FIXTURES/models/qwen" \
    python -m pytest tests/test_real_vllm.py -m integration -vv -s
SINAPSIS_LM_EVAL_MODEL="$FIXTURES/artifacts/qwen-compressed" \
    python -m pytest tests/test_real_vllm.py -m integration -vv -s
```

The shipped YAMLs are the preferred end-to-end test on actual hardware. Run
the smoke pair and comparison before complete task evaluation. Record package
versions, sample counts and any truncation warnings with the resulting reports.


## Native GGUF evaluation (separate environment)

The `LMEvalGGUF` Template runs a local explicitly selected `llama-server` and
uses the native GGUF adapter of lm-eval. It does not dequantize a GGUF into a
Transformers checkpoint. It verifies HF/native tokenizer parity and native
teacher-forced likelihood before scoring; it always terminates its local server.

The tested adapter checkout was EleutherAI lm-evaluation-harness commit
`3f99f338284b4797f9d46768fc399065da887815` (development version 0.4.14.dev0).
Use the already provisioned, clean checkout at that commit or a compatible
harness with the native GGUF adapter. Verify compatibility with the selected native server and checkpoint. Do not combine the pinned vLLM
0.4.11 harness extra with the GGUF extra in the same environment.

Install the `gguf` extra into a separate evaluation environment after installing
the pinned native-adapter checkout with its hf/api/ifeval/math extras. Supply the
exact existing llama-server executable and original local HF tokenizer in the
YAML (no hidden downloads or compilation). For development harness versions,
`harness_checkout` must be the clean checkout that Python actually imports.

```bash
sinx jobs run /path/to/configs/qwen_gguf_f16_smoke.yaml
sinx jobs run /path/to/configs/qwen_gguf_q4_smoke.yaml
sinx jobs run /path/to/configs/qwen_gguf_compare_smoke.yaml
```

The two evaluation agents default to 20 samples/task, greedy generation and CUDA
offload verification using process GPU memory. For CPU evaluation set
`gguf.gpu_layers: 0` and `gguf.verify_cuda: false` in both configs.
Quality reports are compatible within the matched native backend; comparisons
with different backends/versions/settings continue to fail deliberately.

## License

`sinapsis-lm-eval` is available under your choice of the [MIT License](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE). Model weights and third-party runtimes may be subject to separate license terms.

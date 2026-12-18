# Benchmark language model deployment with Sinapsis

Separate three questions: actual Agent request latency, native synthetic engine throughput, and task quality. Run each model in its own job to release memory before loading the next. Never compare llama-bench single-stream kernel tok/s directly to vLLM concurrent throughput.

## GGUF

Prepare a local Qwen HF checkpoint and the pinned llama.cpp tools. In the converter environment use the existing converter Templates:

```bash
sinx jobs run "$CFG/convert_hf_gguf.yaml"
sinx jobs run "$CFG/convert_gguf_quantize.yaml"
```

Edit the explicit converter/executable paths in those YAMLs to the tools already provisioned by your environment. Do not download or build llama.cpp implicitly. The resulting files are `artifacts/qwen-f16.gguf` and `artifacts/qwen-q4.gguf`.

Use the existing CUDA/CPU llama.cpp runtime as provisioned by sinx-infra. Install the benchmark and sub-agent packages in that environment. The inference Agent goes **TextInput → TextToLLMConversation → BenchmarkStart → LLaMACPPTextCompletion → BenchmarkEnd** in a ForLoop. The original conversation packet retains real usage and performance metrics.

```bash
sinx jobs run "$CFG/qwen_gguf_f16_gpu.yaml"
sinx jobs run "$CFG/qwen_gguf_q4_gpu.yaml"
sinx jobs run "$CFG/compare_qwen_gguf_q4_gpu_vs_qwen_gguf_f16_gpu.yaml"
```

The equivalent CPU configurations are included. For the native PP256/TG128/PG workload, use the exact local llama-bench binary (update its path before running):

```bash
sinx jobs run "$CFG/native_gguf_f16_cuda.yaml"
sinx jobs run "$CFG/native_gguf_q4_cuda.yaml"
sinx jobs run "$CFG/compare_native_gguf_q4_vs_f16_cuda.yaml"
```

## vLLM

Use your original and compressed checkpoint (or run the packaged conversion Agent with the LLM Compressor calibration recipe). In the vLLM runtime environment run:

```bash
sinx jobs run "$CFG/qwen_vllm_f16.yaml"
sinx jobs run "$CFG/qwen_vllm_w4.yaml"
sinx jobs run "$CFG/compare_qwen_vllm_w4_vs_qwen_vllm_f16.yaml"
```

For the original native synthetic study, run:

```bash
sinx jobs run "$CFG/native_vllm_f16.yaml"
sinx jobs run "$CFG/native_vllm_w4.yaml"
sinx jobs run "$CFG/compare_native_vllm_latency.yaml"
sinx jobs run "$CFG/compare_native_vllm_throughput.yaml"
```

Each native vLLM agent runs separate latency and throughput operations; the same local tokenizer and engine workload settings are explicit. Throughput reports the native total-token rate (input + output), not an invented decode-only rate.

## Quality

Use the existing `sinapsis-lm-eval[vllm]` package's `qwen_original_smoke.yaml`, `qwen_w4a16_smoke.yaml`, `qwen_compare_smoke.yaml` agents for matched GSM8K, ARC-Easy and IFEval scoring. Full datasets are optional.

For GGUF quality, apply the included additive `sinapsis-lm-eval-gguf.patch` and use its `qwen_gguf_f16_smoke.yaml`, `qwen_gguf_q4_smoke.yaml`, `qwen_gguf_compare_smoke.yaml` agents. Install the same native-adapter development harness revision as the tested smoke study (see the updated evaluator README). The Template owns the local native llama-server lifetime and checks tokenizer parity and native loglikelihood. Comparison validates task identity, prompt hashes, harness/runtime settings and metric keys. Do not label 20-sample smoke scores as full-dataset accuracy.

## MLX

Use the HF→MLX and quantization agents on Apple Silicon, then the supplied `qwen_mlx_fp.yaml`, `qwen_mlx_q4.yaml` and comparison Agent. MLX latency is captured through the same packet contract; token rate and TTFT are included only when the runtime reports usage/performance. No estimated token counts are invented.

All paths are relative to the fixture working directory. Keep model conversion, inference and evaluation in their respective environments. Run via the configured local `sinx jobs run` profile, or `uv run sinx local jobs run` explicitly.

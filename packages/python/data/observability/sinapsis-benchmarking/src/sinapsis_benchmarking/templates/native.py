"""Typed adapters for the native benchmark executables used in the model studies.

Native tools are separate workload protocols, not substitutes for Agent latency.
Launch only an explicitly selected executable with validated arguments, never a
shell. Children are synchronous jobs; no scheduler or daemon is introduced.
"""
import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sinapsis.data_transport import DataContainer, FilePacket
from sinapsis.template import OutputTypes, Template, TemplateAttributes, UIPropertiesMetadata

from sinapsis_benchmarking.evidence import artifact_size, atomic_bytes, file_source, output_path
from sinapsis_benchmarking.templates.comparison import ComparisonAttributes, _Comparison


class NativeReport(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    schema_version: Literal[1] = 1
    kind: Literal["native_benchmark"] = "native_benchmark"
    tool: Literal["llama_bench", "vllm_latency", "vllm_throughput"]
    tool_version: str
    model: str
    artifact_bytes: int = Field(gt=0)
    workload: dict
    device: dict
    metrics: dict[str, float] = Field(min_length=1)
    native: dict | list


class NativeAttributes(TemplateAttributes):
    """Common artifact source and report destination.

    Attributes:
        model_path (str | None): Trusted local checkpoint.
        source_file_index (int | None): Upstream checkpoint FilePacket index.
        output_path (str): Native report JSON destination.
        overwrite (bool): Permit replacing an existing report.
        timeout_seconds (int): Upper limit for the native process lifetime.
    """

    model_path: str | None = None
    source_file_index: int | None = Field(default=None, ge=0)
    output_path: str
    overwrite: bool = False
    timeout_seconds: int = Field(default=1800, gt=0)

    @model_validator(mode="after")
    def source(self) -> Self:
        if (self.model_path is None) == (self.source_file_index is None):
            raise ValueError("Specify exactly one model_path or source_file_index")
        return self


class _Native(Template):
    def paths(self, container):
        attrs = self.attributes
        model = file_source(container, attrs.model_path, attrs.source_file_index)
        output = output_path(attrs.output_path, ".json", attrs.overwrite)
        if model == output or (model.is_dir() and output.is_relative_to(model)):
            raise ValueError("Report must be outside the model artifact")
        return model, output

    def publish(self, container, path, report):
        atomic_bytes(path, (report.model_dump_json(indent=2)+"\n").encode(), self.attributes.overwrite)
        container.files.append(FilePacket(content=str(path), source=self.instance_name))
        self.logger.info(f"Native benchmark: {report.metrics}")
        return container


class LlamaCppBenchmarkAttributes(NativeAttributes):
    """Run the native llama-bench PP/TG/PG workload.

    Attributes:
        executable (Path): Exact local llama-bench binary.
        device (str): CPU or CUDA.
        gpu_layers (int): Requested offload layers for CUDA.
        threads (int): Native CPU thread count.
        prompt_tokens (int): Synthetic prompt tokens.
        generation_tokens (int): Synthetic generation tokens.
        repetitions (int): Native repetitions.
    """

    executable: Path
    device: Literal["cpu", "cuda"] = "cuda"
    gpu_layers: int = Field(default=99, gt=0)
    threads: int = Field(default=8, gt=0)
    prompt_tokens: int = Field(default=256, gt=0)
    generation_tokens: int = Field(default=128, gt=0)
    repetitions: int = Field(default=5, gt=0)


class LlamaCppBenchmark(_Native):
    """Publish the native C++ synthetic benchmark evidence for one local GGUF."""

    AttributesBaseModel = LlamaCppBenchmarkAttributes
    attributes: LlamaCppBenchmarkAttributes
    UIProperties = UIPropertiesMetadata(category="Benchmarking", output_type=OutputTypes.MULTIMODAL,
                                       tags=["benchmark", "llama.cpp"])

    def execute(self, container: DataContainer) -> DataContainer:
        a = self.attributes
        model, output = self.paths(container)
        if not model.is_file() or model.suffix.lower() != ".gguf":
            raise ValueError("Expected a local GGUF file")
        with model.open("rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError("Invalid GGUF magic")
        executable = a.executable.expanduser().resolve(strict=True)
        layers = a.gpu_layers if a.device == "cuda" else 0
        args = [str(executable), "-m", str(model), "-ngl", str(layers), "-t", str(a.threads),
                "-p", str(a.prompt_tokens), "-n", str(a.generation_tokens),
                "-pg", f"{a.prompt_tokens},{a.generation_tokens}", "-r", str(a.repetitions), "-o", "json"]
        env = os.environ.copy()
        if a.device == "cpu":
            env.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="")
        result = subprocess.run(args, env=env, check=True, timeout=a.timeout_seconds, stdout=subprocess.PIPE, text=True)
        rows = json.loads(result.stdout)
        tests = {(r["n_prompt"], r["n_gen"]): r for r in rows}
        pp, tg, pg = (a.prompt_tokens, 0), (0, a.generation_tokens), (a.prompt_tokens, a.generation_tokens)
        if len(rows) != 3 or set(tests) != {pp, tg, pg}:
            raise ValueError("Unexpected llama-bench workload")
        if any(r["n_gpu_layers"] != layers or (layers and "CUDA" not in r["backends"].upper()) for r in rows):
            raise RuntimeError("Requested benchmark execution backend not confirmed")
        if any(len(r["samples_ns"]) != a.repetitions or r["avg_ts"] <= 0 or r["avg_ns"] <= 0 for r in rows):
            raise ValueError("Invalid native benchmark repetitions or timings")
        report = NativeReport(
            tool="llama_bench", tool_version=rows[0]["build_commit"], model=str(model),
            artifact_bytes=artifact_size(model),
            workload={"prompt_tokens": a.prompt_tokens, "generation_tokens": a.generation_tokens,
                      "threads": a.threads, "repetitions": a.repetitions},
            device={"requested_device": a.device, "gpu_layers": layers, "cpu": rows[0]["cpu_info"],
                    "gpu": rows[0]["gpu_info"], "backends": rows[0]["backends"]},
            metrics={"prefill_tokens_per_second": tests[pp]["avg_ts"], "decode_tokens_per_second": tests[tg]["avg_ts"],
                     "combined_ms": tests[pg]["avg_ns"]/1e6}, native=rows,
        )
        return self.publish(container, output, report)


class VLLMNativeBenchmarkAttributes(NativeAttributes):
    """Run vLLM's official latency or random-prompt throughput command.

    Attributes:
        mode (str): Native latency or throughput workload.
        tokenizer_path (Path): Same local tokenizer directory for matched benchmarks.
        dtype (str): Engine activation precision.
        max_model_len (int): Maximum context length.
        gpu_memory_utilization (float): Fraction of device memory.
        max_num_seqs (int): Maximum concurrent sequences.
        max_num_batched_tokens (int): Scheduler token limit.
        seed (int): Synthetic request seed.
        input_tokens (int): Input token length.
        output_tokens (int): Generation token length.
        batch_size (int): Latency request batch size.
        warmup (int): Native latency warmup iterations.
        repeats (int): Native latency measured iterations.
        num_prompts (int): Throughput request count.
    """

    mode: Literal["latency", "throughput"] = "latency"
    tokenizer_path: Path
    dtype: Literal["auto", "float16", "bfloat16", "float32"] = "bfloat16"
    max_model_len: int = Field(default=2048, gt=0)
    gpu_memory_utilization: float = Field(default=0.5, gt=0, le=1)
    max_num_seqs: int = Field(default=16, gt=0)
    max_num_batched_tokens: int = Field(default=2048, gt=0)
    seed: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=256, gt=0)
    output_tokens: int = Field(default=128, gt=0)
    batch_size: int = Field(default=1, gt=0)
    warmup: int = Field(default=10, ge=0)
    repeats: int = Field(default=30, gt=0)
    num_prompts: int = Field(default=256, gt=0)


class VLLMNativeBenchmark(_Native):
    """Use the installed vLLM benchmark utility; keep synthetic metrics distinct from agent latency."""

    AttributesBaseModel = VLLMNativeBenchmarkAttributes
    attributes: VLLMNativeBenchmarkAttributes
    UIProperties = UIPropertiesMetadata(category="Benchmarking", output_type=OutputTypes.MULTIMODAL,
                                       tags=["benchmark", "vllm"])

    def execute(self, container: DataContainer) -> DataContainer:
        a = self.attributes
        model, output = self.paths(container)
        tokenizer = a.tokenizer_path.expanduser().resolve(strict=True)
        if not model.is_dir() or not (model/"config.json").is_file() or not tokenizer.is_dir():
            raise ValueError("Expected local model and tokenizer directories")
        # Execute only the CLI belonging to the active interpreter, not another PATH environment.
        executable = Path(sys.executable).parent / "vllm"
        if not executable.is_file():
            raise FileNotFoundError("Install vLLM in the same environment as sinx")
        common = [str(executable), "bench", a.mode, "--model", str(model), "--tokenizer", str(tokenizer),
                  "--dtype", a.dtype, "--max-model-len", str(a.max_model_len),
                  "--gpu-memory-utilization", str(a.gpu_memory_utilization), "--max-num-seqs", str(a.max_num_seqs),
                  "--max-num-batched-tokens", str(a.max_num_batched_tokens), "--no-enable-prefix-caching",
                  "--seed", str(a.seed)]
        if a.mode == "latency":
            mode_args = ["--input-len", str(a.input_tokens), "--output-len", str(a.output_tokens),
                         "--batch-size", str(a.batch_size), "--num-iters-warmup", str(a.warmup),
                         "--num-iters", str(a.repeats)]
        else:
            mode_args = ["--dataset-name", "random", "--random-input-len", str(a.input_tokens),
                         "--random-output-len", str(a.output_tokens), "--num-prompts", str(a.num_prompts)]
        with TemporaryDirectory(prefix="sinapsis-vllm-bench-") as tmp:
            target = Path(tmp)/"native.json"
            subprocess.run([*common, *mode_args, "--output-json", str(target)], check=True, timeout=a.timeout_seconds)
            raw = json.loads(target.read_text())
        if a.mode == "latency":
            if len(raw["latencies"]) != a.repeats or any(v <= 0 for v in raw["latencies"]):
                raise ValueError("Unexpected native latency samples")
            metrics = {"mean_latency_ms": 1000*raw["avg_latency"]}
            metrics.update({f"p{k}_ms": 1000*v for k,v in raw["percentiles"].items()})
        else:
            if raw["num_requests"] != a.num_prompts or raw["elapsed_time"] <= 0:
                raise ValueError("Unexpected native throughput workload")
            metrics = {"requests_per_second": raw["requests_per_second"], "total_tokens_per_second": raw["tokens_per_second"]}
        workload = a.model_dump(exclude={"metadata", "model_path", "source_file_index", "output_path", "overwrite",
                                         "timeout_seconds", "tokenizer_path"}, mode="json")
        workload["tokenizer_path"] = str(tokenizer)
        report = NativeReport(tool="vllm_"+a.mode, tool_version=version("vllm"), model=str(model),
                              artifact_bytes=artifact_size(model), workload=workload,
                              device={"CUDA_VISIBLE_DEVICES": os.getenv("CUDA_VISIBLE_DEVICES")},
                              metrics=metrics, native=raw)
        return self.publish(container, output, report)


class NativeBenchmarkComparison(_Comparison):
    """Compare only identical native benchmark protocols and workload settings."""

    AttributesBaseModel = ComparisonAttributes
    attributes: ComparisonAttributes
    UIProperties = UIPropertiesMetadata(category="Benchmarking", output_type=OutputTypes.MULTIMODAL,
                                       tags=["benchmark", "native", "comparison"])

    def execute(self, container: DataContainer) -> DataContainer:
        ref, cand, out = self.paths(container)
        a, b = (NativeReport.model_validate_json(p.read_text()) for p in (ref, cand))
        for field in ("tool", "tool_version", "workload"):
            if getattr(a, field) != getattr(b, field):
                raise ValueError(f"Native benchmark {field} differs")
        if a.metrics.keys() != b.metrics.keys():
            raise ValueError("Native metric sets differ")
        rows = []
        for name, baseline in a.metrics.items():
            value = b.metrics[name]
            if min(baseline, value) <= 0:
                raise ValueError("Expected positive native benchmark values")
            lower = name.endswith("_ms")
            rows.append({"metric":name,"reference":baseline,"candidate":value,"lower_is_better":lower,
                         "speedup":baseline/value if lower else value/baseline})
        return self.publish(container,out,{"schema_version":1,"kind":"native_benchmark_comparison",
            "reference":a.model_dump(),"candidate":b.model_dump(),"metrics":rows,
            "artifact_size_reduction_fraction":1-b.artifact_bytes/a.artifact_bytes})

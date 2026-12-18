"""Lazy binding to the LM Evaluation Harness public Python API."""

from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from pydantic import BaseModel, ConfigDict, Field

from sinapsis_lm_eval.reports import EvaluationReport, EvaluationSettings, build_report


class VLLMOptions(BaseModel):
    """Explicit vLLM arguments forwarded through the harness adapter.

    Attributes:
        gpu_memory_utilization (float): Fraction of total device memory.
        max_num_seqs (int): Maximum concurrent requests per iteration.
        max_num_batched_tokens (int): Maximum scheduled tokens per iteration.
        tensor_parallel_size (int): Number of devices for tensor parallelism.
        enforce_eager (bool): Disable CUDA graph capture if True.
        batch_size (int): Harness request batch size.
    """

    model_config = ConfigDict(extra="forbid")

    gpu_memory_utilization: float = Field(default=0.5, gt=0, le=1)
    max_num_seqs: int = Field(default=16, gt=0)
    max_num_batched_tokens: int = Field(default=2048, gt=0)
    tensor_parallel_size: int = Field(default=1, gt=0)
    enforce_eager: bool = False
    batch_size: int = Field(default=16, gt=0)


def evaluation_kwargs(model: Path, settings: EvaluationSettings, options: VLLMOptions) -> dict:
    """Translate validated settings to the upstream API without hidden defaults."""
    model_args = options.model_dump(exclude={"batch_size"})
    model_args.update(
        pretrained=str(model),
        dtype=settings.dtype,
        max_model_len=settings.max_model_len,
        seed=settings.seed,
        trust_remote_code=False,
        enable_prefix_caching=False,
    )
    return {
        "model": "vllm",
        "model_args": model_args,
        "tasks": settings.tasks,
        "num_fewshot": settings.num_fewshot,
        "batch_size": options.batch_size,
        "limit": settings.limit,
        "log_samples": True,
        "bootstrap_iters": settings.bootstrap_iters,
        "apply_chat_template": settings.apply_chat_template,
        "fewshot_as_multiturn": settings.fewshot_as_multiturn,
        "gen_kwargs": settings.generation_kwargs or None,
        "random_seed": settings.seed,
        "numpy_random_seed": settings.seed,
        "torch_random_seed": settings.seed,
        "fewshot_random_seed": settings.seed,
        "confirm_run_unsafe_code": False,
    }


def evaluate_vllm(model: Path, settings: EvaluationSettings, options: VLLMOptions) -> EvaluationReport:
    """Evaluate one saved HF checkpoint via native vLLM and the harness.

    The harness owns model/request state for this blocking call. Use a separate
    Sinapsis job per checkpoint so process exit frees the GPU engine.
    """
    try:
        from lm_eval import simple_evaluate
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Install sinapsis-lm-eval[vllm] and its task dependencies in the evaluation environment."
        ) from exc
    started = perf_counter()
    native = simple_evaluate(**evaluation_kwargs(model, settings, options))
    if native is None:
        raise RuntimeError("lm-eval returned no results; run evaluation on its coordinator process")
    return build_report(
        native,
        model=str(model),
        backend_version=version("vllm"),
        harness_version=version("lm-eval"),
        settings=settings,
        runtime_options=options.model_dump(),
        elapsed_seconds=perf_counter() - started,
    )

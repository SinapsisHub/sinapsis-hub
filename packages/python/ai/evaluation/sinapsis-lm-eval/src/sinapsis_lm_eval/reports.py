"""Versioned, JSON-safe evaluation evidence and strict like-for-like comparisons.

The report does not serialize live models, tensors or framework containers. Native
harness sample hashes identify the evaluated documents, prompts and targets.
"""

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ReportModel(BaseModel):
    """Strict model shared by the evaluation and comparison reports."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class EvaluationSettings(ReportModel):
    """Settings that must agree when comparing checkpoint quality."""

    tasks: list[str]
    limit: int | None = None
    num_fewshot: int | None = None
    seed: int
    apply_chat_template: bool
    fewshot_as_multiturn: bool
    max_model_len: int
    dtype: str
    bootstrap_iters: int
    generation_kwargs: dict[str, str | int | float | bool] = Field(default_factory=dict)


class MetricResult(ReportModel):
    """Native harness aggregate; values remain in the original metric units."""

    value: float
    stderr: float | None = None
    higher_is_better: bool | None = None


class TaskResult(ReportModel):
    """Evidence and aggregate scores for a single concrete benchmark task."""

    version: str
    fewshot: int
    sample_count: int = Field(gt=0)
    sample_fingerprint: str = Field(pattern=r"^[a-f0-9]{64}$")
    metrics: dict[str, MetricResult] = Field(min_length=1)


class EvaluationReport(ReportModel):
    """Stable evaluation artifact, independent of the evaluation backend."""

    schema_version: Literal[1] = 1
    model: str
    backend: Literal["vllm", "llama.cpp"]
    backend_version: str
    harness_version: str
    settings: EvaluationSettings
    runtime_options: dict[str, int | float | bool] = Field(default_factory=dict)
    elapsed_seconds: float = Field(ge=0)
    tasks: dict[str, TaskResult] = Field(min_length=1)


class MetricComparison(ReportModel):
    """Candidate minus reference, with the original direction preserved."""

    task: str
    metric: str
    reference: float
    candidate: float
    delta: float
    higher_is_better: bool | None
    reference_stderr: float | None
    candidate_stderr: float | None
    sample_count: int


class ComparisonReport(ReportModel):
    """Descriptive comparison, not a statistical significance or release gate."""

    schema_version: Literal[1] = 1
    reference_model: str
    candidate_model: str
    harness_version: str
    metrics: list[MetricComparison] = Field(min_length=1)


def _finite_number(value: object, *, label: str) -> float:
    """Reject non-numeric or non-finite native metric values."""
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{label}: expected a finite numeric value, got {value!r}")
    return float(value)


def _stderr(value: object) -> float | None:
    """The harness reports unavailable standard errors as N/A or NaN."""
    if value is None or value == "N/A":
        return None
    if isinstance(value, Real) and not math.isfinite(value):
        return None
    return _finite_number(value, label="stderr")


def _sample_evidence(task: str, samples: list[dict]) -> tuple[int, str]:
    """Hash sorted native document, prompt, target and filter identifiers.

    A document may appear for multiple answer filters; count unique document
    IDs, but include each filter in the fingerprint. Fail rather than compare
    different prompts or undocumented sample subsets.
    """
    if not samples:
        raise ValueError(f"{task}: no logged samples; cannot verify evaluation evidence")
    keys = ("doc_id", "filter", "doc_hash", "prompt_hash", "target_hash")
    identities: set[tuple[str, ...]] = set()
    documents: set[str] = set()
    for sample in samples:
        if any(key not in sample or sample[key] is None for key in keys):
            raise ValueError(f"{task}: missing sample identity fields; check lm-eval version")
        identity = tuple(str(sample[key]) for key in keys)
        if identity in identities:
            raise ValueError(f"{task}: duplicate sample/filter identity")
        identities.add(identity)
        documents.add(identity[0])
    canonical = json.dumps(sorted(identities), ensure_ascii=False, separators=(",", ":"))
    return len(documents), hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_report(
    native: Mapping,
    *,
    model: str,
    backend_version: str,
    harness_version: str,
    settings: EvaluationSettings,
    elapsed_seconds: float,
    runtime_options: dict[str, int | float | bool] | None = None,
    backend: Literal["vllm", "llama.cpp"] = "vllm",
) -> EvaluationReport:
    """Extract explicit task aggregates and provenance from simple_evaluate.

    Only concrete tasks with native logged samples are supported in this first
    version; group aggregates and custom tasks require a separate adapter.
    """
    tasks: dict[str, TaskResult] = {}
    for task in settings.tasks:
        try:
            aggregate = native["results"][task]
            samples = native["samples"][task]
            version = native["versions"][task]
            fewshot = native["n-shot"][task]
            directions = native["higher_is_better"][task]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"{task}: missing native task results/provenance") from exc
        count, fingerprint = _sample_evidence(task, samples)
        native_count = native.get("n-samples", {}).get(task, {}).get("effective")
        if native_count is not None and native_count != count:
            raise ValueError(f"{task}: logged sample count {count} differs from native count {native_count}")
        metrics: dict[str, MetricResult] = {}
        for key, value in aggregate.items():
            # Ignore display aliases and companion standard errors.
            metric, separator, filter_name = key.partition(",")
            if not separator or metric.endswith("_stderr"):
                continue
            direction = directions.get(metric)
            metrics[key] = MetricResult(
                value=_finite_number(value, label=f"{task}/{key}"),
                stderr=_stderr(aggregate.get(f"{metric}_stderr,{filter_name}")),
                higher_is_better=direction if isinstance(direction, bool) else None,
            )
        tasks[task] = TaskResult(
            version=str(version),
            fewshot=fewshot,
            sample_count=count,
            sample_fingerprint=fingerprint,
            metrics=metrics,
        )
    return EvaluationReport(
        model=model,
        backend=backend,
        backend_version=backend_version,
        harness_version=harness_version,
        settings=settings,
        runtime_options=runtime_options or {},
        elapsed_seconds=elapsed_seconds,
        tasks=tasks,
    )


def compare_reports(reference: EvaluationReport, candidate: EvaluationReport) -> ComparisonReport:
    """Compare only matched tasks, settings, native metric keys and examples."""
    for key in ("harness_version", "backend", "backend_version", "settings", "runtime_options"):
        if getattr(reference, key) != getattr(candidate, key):
            raise ValueError(f"Evaluation {key} differs; rerun with matching settings")
    if reference.tasks.keys() != candidate.tasks.keys():
        raise ValueError("Evaluation task sets differ")
    rows: list[MetricComparison] = []
    for task, baseline in reference.tasks.items():
        comparison = candidate.tasks[task]
        for key in ("version", "fewshot", "sample_count", "sample_fingerprint"):
            if getattr(baseline, key) != getattr(comparison, key):
                raise ValueError(f"{task}: evaluation {key} differs; comparison would be unfair")
        if baseline.metrics.keys() != comparison.metrics.keys():
            raise ValueError(f"{task}: metric sets differ")
        for metric, base in baseline.metrics.items():
            result = comparison.metrics[metric]
            if base.higher_is_better != result.higher_is_better:
                raise ValueError(f"{task}/{metric}: metric direction differs")
            rows.append(
                MetricComparison(
                    task=task,
                    metric=metric,
                    reference=base.value,
                    candidate=result.value,
                    delta=result.value - base.value,
                    higher_is_better=base.higher_is_better,
                    reference_stderr=base.stderr,
                    candidate_stderr=result.stderr,
                    sample_count=baseline.sample_count,
                )
            )
    return ComparisonReport(
        reference_model=reference.model,
        candidate_model=candidate.model,
        harness_version=reference.harness_version,
        metrics=rows,
    )


def ensure_output(path: str, overwrite: bool) -> Path:
    """Validate destination before starting expensive evaluation."""
    destination = Path(path).expanduser().resolve()
    if destination.suffix.lower() != ".json":
        raise ValueError(f"Expected a JSON output path: {destination}")
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Report already exists: {destination}; choose a new path or enable overwrite")
    return destination


def write_report(report: ReportModel, destination: Path, *, overwrite: bool) -> None:
    """Publish a complete JSON report atomically on the local filesystem."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=destination.parent, encoding="utf-8", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(report.model_dump_json(indent=2) + "\n")
        if overwrite:
            os.replace(temporary, destination)
        else:
            # Atomic create, with no accidental replacement by concurrent jobs.
            os.link(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_report(path: str | Path) -> EvaluationReport:
    """Read a previously published report using its explicit versioned schema."""
    return EvaluationReport.model_validate_json(Path(path).expanduser().read_text(encoding="utf-8"))

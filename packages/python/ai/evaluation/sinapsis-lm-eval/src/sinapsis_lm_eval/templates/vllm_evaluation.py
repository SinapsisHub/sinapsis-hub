"""Evaluate one HF-format checkpoint with the vLLM-backed harness."""

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator
from sinapsis.data_transport import DataContainer, FilePacket
from sinapsis.template import OutputTypes, Template, TemplateAttributes, UIPropertiesMetadata

from sinapsis_lm_eval.backend import VLLMOptions, evaluate_vllm
from sinapsis_lm_eval.reports import EvaluationSettings, ensure_output, write_report


class LMEvalVLLMAttributes(TemplateAttributes):
    """Configure an evaluation run over a single saved model.

    Attributes:
        model_path (str | None): Local HF-format model directory.
        source_file_index (int | None): Zero-based input FilePacket index for
            a checkpoint directory. Mutually exclusive with model_path.
        tasks (list[str]): Concrete lm-eval task names (not groups).
        output_path (str): Destination evaluation JSON report.
        limit (int | None): Maximum examples per task; None uses full splits.
        num_fewshot (int | None): Number of demonstrations; None uses task defaults.
        apply_chat_template (bool): Apply model tokenizer chat template.
        fewshot_as_multiturn (bool): Format demonstrations as distinct turns.
        dtype (str): vLLM activation dtype; auto uses the checkpoint default.
        max_model_len (int): Maximum model context in tokens.
        seed (int): Seed for harness RNGs and vLLM.
        bootstrap_iters (int): Iterations for native metric standard errors.
        generation_kwargs (dict): Optional native generation overrides, e.g.
            temperature; empty uses each task's defaults.
        vllm (VLLMOptions): GPU, context scheduling and batching options.
        overwrite (bool): Permit replacing an existing report. Defaults to False.
    """

    model_path: str | None = Field(default=None, min_length=1)
    source_file_index: int | None = Field(default=None, ge=0)
    tasks: list[str] = Field(default_factory=lambda: ["gsm8k", "arc_easy", "ifeval"], min_length=1)
    output_path: str = Field(min_length=1)
    limit: int | None = Field(default=None, gt=0)
    num_fewshot: int | None = Field(default=0, ge=0)
    apply_chat_template: bool = True
    fewshot_as_multiturn: bool = False
    dtype: Literal["auto", "float16", "bfloat16", "float32"] = "auto"
    max_model_len: int = Field(default=4096, gt=0)
    seed: int = Field(default=0, ge=0)
    bootstrap_iters: int = Field(default=1000, ge=0)
    generation_kwargs: dict[str, str | int | float | bool] = Field(default_factory=dict)
    vllm: VLLMOptions = Field(default_factory=VLLMOptions)
    overwrite: bool = False

    @model_validator(mode="after")
    def validate_sources(self) -> Self:
        """Require exactly one checkpoint source and unique concrete tasks."""
        if (self.model_path is None) == (self.source_file_index is None):
            raise ValueError("Specify exactly one of model_path and source_file_index")
        if len(set(self.tasks)) != len(self.tasks) or any(not task.strip() for task in self.tasks):
            raise ValueError("tasks must contain distinct, non-empty task names")
        if self.fewshot_as_multiturn and not self.apply_chat_template:
            raise ValueError("fewshot_as_multiturn requires apply_chat_template")
        return self

    def settings(self) -> EvaluationSettings:
        """Collect the settings used to enforce matched quality comparisons."""
        return EvaluationSettings(
            tasks=self.tasks,
            limit=self.limit,
            num_fewshot=self.num_fewshot,
            seed=self.seed,
            apply_chat_template=self.apply_chat_template,
            fewshot_as_multiturn=self.fewshot_as_multiturn,
            max_model_len=self.max_model_len,
            dtype=self.dtype,
            bootstrap_iters=self.bootstrap_iters,
            generation_kwargs=self.generation_kwargs,
        )


class LMEvalVLLM(Template):
    """Run native lm-eval scoring, then append a JSON report FilePacket.

    One DataContainer enters and the same container is returned. All original
    packets are preserved. A fixed checkpoint is supplied in attributes or an
    upstream FilePacket identifies its local HF-format directory. This Template
    works on empty containers for standalone evaluation jobs. It does not cache
    a model across calls; one execution is one blocking evaluation. Run in
    single-execution Agents and use separate jobs for different checkpoints.
    """

    AttributesBaseModel = LMEvalVLLMAttributes
    UIProperties = UIPropertiesMetadata(
        category="Evaluation", output_type=OutputTypes.MULTIMODAL,
        tags=["llm", "evaluation", "vllm"],
    )
    attributes: LMEvalVLLMAttributes

    def _model_path(self, container: DataContainer) -> Path:
        """Resolve the configured source without modifying upstream FilePackets."""
        configured = self.attributes.model_path
        if configured is None:
            index = self.attributes.source_file_index
            if index is None or index >= len(container.files):
                raise ValueError("Configured model source FilePacket is missing")
            configured = container.files[index].content
        if not isinstance(configured, (str, Path)):
            raise ValueError("Model source must identify a local checkpoint directory")
        model = Path(configured).expanduser().resolve(strict=True)
        if not model.is_dir() or not (model / "config.json").is_file():
            raise ValueError(f"Expected a saved HF-format model directory with config.json: {model}")
        return model

    def execute(self, container: DataContainer) -> DataContainer:
        """Evaluate, persist the report, and append the output artifact."""
        model = self._model_path(container)
        destination = ensure_output(self.attributes.output_path, self.attributes.overwrite)
        if destination.is_relative_to(model):
            raise ValueError("Evaluation output must be outside the source checkpoint directory")
        settings = self.attributes.settings()
        self.logger.info(f"Evaluating {model} on {settings.tasks}")
        report = evaluate_vllm(model, settings, self.attributes.vllm)
        write_report(report, destination, overwrite=self.attributes.overwrite)
        container.files.append(FilePacket(content=str(destination), source=self.instance_name))
        self.logger.info(f"Evaluation completed in {report.elapsed_seconds:.1f}s: {destination}")
        return container

"""Evaluate one local GGUF checkpoint through a privately owned native llama-server."""
from pathlib import Path
from typing import Self

from pydantic import Field, model_validator
from sinapsis.data_transport import DataContainer, FilePacket
from sinapsis.template import OutputTypes, Template, TemplateAttributes, UIPropertiesMetadata

from sinapsis_lm_eval.gguf_backend import GGUFOptions, evaluate_gguf
from sinapsis_lm_eval.reports import EvaluationSettings, ensure_output, write_report


class LMEvalGGUFAttributes(TemplateAttributes):
    """Native GGUF quality evaluation settings.

    Attributes:
        model_path (str | None): Local GGUF artifact.
        source_file_index (int | None): Input FilePacket referencing the model.
        tokenizer_path (Path): Original local HF tokenizer directory.
        server_executable (Path): Exact native llama-server executable.
        harness_checkout (Path | None): Required clean checkout for development harness versions.
        tasks (list[str]): Concrete lm-eval task identifiers.
        limit (int | None): Number of examples per task, or None for full evaluation.
        num_fewshot (int): Number of demonstrations.
        max_model_len (int): Context length per server slot.
        seed (int): Seed for the server and harness.
        bootstrap_iters (int): Native uncertainty estimation iterations.
        gguf (GGUFOptions): Local server and generation options.
        output_path (str): Evaluation report destination.
        overwrite (bool): Permit replacing an existing report.
    """

    model_path: str | None = None
    source_file_index: int | None = Field(default=None, ge=0)
    tokenizer_path: Path
    server_executable: Path
    harness_checkout: Path | None = None
    tasks: list[str] = Field(default_factory=lambda: ["gsm8k","arc_easy","ifeval"], min_length=1)
    limit: int | None = Field(default=20, gt=0)
    num_fewshot: int = Field(default=0, ge=0)
    max_model_len: int = Field(default=4096, gt=0)
    seed: int = Field(default=0, ge=0)
    bootstrap_iters: int = Field(default=1000, ge=0)
    gguf: GGUFOptions = Field(default_factory=GGUFOptions)
    output_path: str
    overwrite: bool = False

    @model_validator(mode="after")
    def sources(self) -> Self:
        if (self.model_path is None) == (self.source_file_index is None):
            raise ValueError("Specify exactly one model path or FilePacket index")
        if len(set(self.tasks)) != len(self.tasks) or any(not x.strip() for x in self.tasks):
            raise ValueError("Provide distinct concrete task names")
        return self


class LMEvalGGUF(Template):
    """Run one matched, blocking native evaluation and append the durable JSON FilePacket.

    Uses a trusted explicit local server executable, binds loopback only, and
    terminates it in a finally block. The upstream harness owns task evaluation.
    Existing packet contents and other modalities are preserved.
    """

    AttributesBaseModel = LMEvalGGUFAttributes
    attributes: LMEvalGGUFAttributes
    UIProperties = UIPropertiesMetadata(category="Evaluation", output_type=OutputTypes.MULTIMODAL,
                                       tags=["llm", "evaluation", "gguf"])

    def execute(self, container: DataContainer) -> DataContainer:
        a = self.attributes
        source = a.model_path
        if source is None:
            if a.source_file_index is None or a.source_file_index >= len(container.files):
                raise ValueError("Missing GGUF FilePacket")
            source = container.files[a.source_file_index].content
        model = Path(source).expanduser().resolve(strict=True)
        if not model.is_file() or model.suffix.lower() != ".gguf":
            raise ValueError("Expected a local saved GGUF file")
        with model.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise ValueError("Invalid GGUF magic")
        tokenizer = a.tokenizer_path.expanduser().resolve(strict=True)
        binary = a.server_executable.expanduser().resolve(strict=True)
        output = ensure_output(a.output_path, a.overwrite)
        settings = EvaluationSettings(tasks=a.tasks,limit=a.limit,num_fewshot=a.num_fewshot,seed=a.seed,
            apply_chat_template=True,fewshot_as_multiturn=False,max_model_len=a.max_model_len,dtype="auto",
            bootstrap_iters=a.bootstrap_iters,generation_kwargs={"temperature":0.0})
        report = evaluate_gguf(model, tokenizer, binary, a.harness_checkout,settings,a.gguf,output.with_suffix(".server.log"))
        write_report(report, output, overwrite=a.overwrite)
        container.files.append(FilePacket(content=str(output),source=self.instance_name))
        return container

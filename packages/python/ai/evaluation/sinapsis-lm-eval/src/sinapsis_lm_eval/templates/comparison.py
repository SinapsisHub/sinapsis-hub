"""Compare two saved LM evaluation reports without loading either model."""

from pathlib import Path
from typing import Self

from pydantic import Field, model_validator
from sinapsis.data_transport import DataContainer, FilePacket
from sinapsis.template import OutputTypes, Template, TemplateAttributes, UIPropertiesMetadata

from sinapsis_lm_eval.reports import compare_reports, ensure_output, read_report, write_report


class LMEvalComparisonAttributes(TemplateAttributes):
    """Compare matching evaluation reports from paths or input packets.

    Attributes:
        reference_path (str | None): Baseline evaluation report path.
        candidate_path (str | None): Candidate evaluation report path.
        reference_file_index (int | None): Zero-based baseline FilePacket index.
        candidate_file_index (int | None): Zero-based candidate FilePacket index.
        output_path (str): Comparison JSON destination.
        overwrite (bool): Permit replacing a previous comparison report.
    """

    reference_path: str | None = Field(default=None, min_length=1)
    candidate_path: str | None = Field(default=None, min_length=1)
    reference_file_index: int | None = Field(default=None, ge=0)
    candidate_file_index: int | None = Field(default=None, ge=0)
    output_path: str = Field(min_length=1)
    overwrite: bool = False

    @model_validator(mode="after")
    def validate_sources(self) -> Self:
        """Choose a complete, unambiguous reference/candidate source pair."""
        paths = self.reference_path is not None and self.candidate_path is not None
        indices = self.reference_file_index is not None and self.candidate_file_index is not None
        any_paths = self.reference_path is not None or self.candidate_path is not None
        any_indices = self.reference_file_index is not None or self.candidate_file_index is not None
        if not ((paths and not any_indices) or (indices and not any_paths)):
            raise ValueError("Specify both report paths OR both FilePacket indices")
        return self


class LMEvalComparison(Template):
    """Compare matched metrics and emit a versioned JSON FilePacket.

    This operation is CPU-only and does not import lm-eval or any model backend.
    The input container and unrelated packets are preserved. Incompatible
    versions, settings, sample identities, metrics or task sets raise instead
    of producing misleading deltas. No release threshold is imposed.
    """

    AttributesBaseModel = LMEvalComparisonAttributes
    UIProperties = UIPropertiesMetadata(
        category="Evaluation", output_type=OutputTypes.MULTIMODAL,
        tags=["llm", "evaluation"],
    )
    attributes: LMEvalComparisonAttributes

    def _report_path(self, container: DataContainer, path: str | None, index: int | None) -> Path:
        """Resolve an explicitly named input report."""
        if path is None:
            if index is None or index >= len(container.files):
                raise ValueError("Configured evaluation report FilePacket is missing")
            path = container.files[index].content
        if not isinstance(path, (str, Path)):
            raise ValueError("Report source must identify a local JSON file")
        return Path(path).expanduser().resolve(strict=True)

    def execute(self, container: DataContainer) -> DataContainer:
        """Publish a comparison only after validating the source evidence."""
        attrs = self.attributes
        reference = self._report_path(container, attrs.reference_path, attrs.reference_file_index)
        candidate = self._report_path(container, attrs.candidate_path, attrs.candidate_file_index)
        destination = ensure_output(attrs.output_path, attrs.overwrite)
        if reference == candidate or destination in {reference, candidate}:
            raise ValueError("Reference, candidate, and destination must be distinct files")
        report = compare_reports(read_report(reference), read_report(candidate))
        write_report(report, destination, overwrite=attrs.overwrite)
        container.files.append(FilePacket(content=str(destination), source=self.instance_name))
        for metric in report.metrics:
            self.logger.info(
                f"{metric.task}/{metric.metric}: {metric.reference:.4f} -> "
                f"{metric.candidate:.4f} (delta {metric.delta:+.4f}, n={metric.sample_count})"
            )
        return container

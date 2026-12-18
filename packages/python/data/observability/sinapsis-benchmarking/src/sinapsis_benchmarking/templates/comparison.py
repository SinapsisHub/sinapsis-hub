"""Compare saved benchmark evidence independently of model SDKs."""
from typing import Literal, Self

from pydantic import Field, model_validator
from sinapsis.data_transport import DataContainer, FilePacket
from sinapsis.template import OutputTypes, Template, TemplateAttributes, UIPropertiesMetadata

from sinapsis_benchmarking.evidence import TimingReport, atomic_bytes, compare_timing, file_source, output_path
from sinapsis_benchmarking.numerical import compare_snapshots


class ComparisonAttributes(TemplateAttributes):
    """Select two local report artifacts by path or packet index.

    Attributes:
        reference_path (str | None): Reference report path.
        candidate_path (str | None): Candidate report path.
        reference_file_index (int | None): Input reference FilePacket index.
        candidate_file_index (int | None): Input candidate FilePacket index.
        allow_unverified_workload (bool): Allow missing content fingerprints with an explicit workload declaration.
        output_path (str): JSON comparison artifact.
        overwrite (bool): Permit replacing the output file.
    """

    reference_path: str | None = None
    candidate_path: str | None = None
    reference_file_index: int | None = Field(default=None, ge=0)
    candidate_file_index: int | None = Field(default=None, ge=0)
    allow_unverified_workload: bool = False
    output_path: str
    overwrite: bool = False

    @model_validator(mode="after")
    def sources(self) -> Self:
        for path, index in ((self.reference_path, self.reference_file_index),
                            (self.candidate_path, self.candidate_file_index)):
            if (path is None) == (index is None):
                raise ValueError("Select exactly one path or FilePacket index for each report")
        return self


class _Comparison(Template):
    def paths(self, container):
        attrs = self.attributes
        ref = file_source(container, attrs.reference_path, attrs.reference_file_index)
        cand = file_source(container, attrs.candidate_path, attrs.candidate_file_index)
        out = output_path(attrs.output_path, ".json", attrs.overwrite)
        if len({ref, cand, out}) != 3:
            raise ValueError("Reference, candidate and output must be distinct")
        return ref, cand, out

    def publish(self, container, out, report):
        import json

        atomic_bytes(out, (json.dumps(report, indent=2, allow_nan=False)+"\n").encode(), self.attributes.overwrite)
        container.files.append(FilePacket(content=str(out), source=self.instance_name))
        self.logger.info(f"Comparison report: {out}")
        return container


class BenchmarkComparison(_Comparison):
    """Compare matched measured workloads and model footprint without loading models."""

    AttributesBaseModel = ComparisonAttributes
    attributes: ComparisonAttributes
    UIProperties = UIPropertiesMetadata(category="Benchmarking", output_type=OutputTypes.MULTIMODAL,
                                       tags=["benchmark", "comparison"])

    def execute(self, container: DataContainer) -> DataContainer:
        ref, cand, out = self.paths(container)
        report = compare_timing(TimingReport.model_validate_json(ref.read_text()),
                                TimingReport.model_validate_json(cand.read_text()),
                                self.attributes.allow_unverified_workload)
        return self.publish(container, out, report)


class PacketArrayComparisonAttributes(ComparisonAttributes):
    """Compare snapshots in a declared output convention.

    Attributes:
        mode (str): Generic numerical arrays, [1,classes] logits, or raw YOLO11 [1,4+C,N].
        rtol (float): Reference-relative tolerance for diagnostic allclose.
        atol (float): Absolute tolerance for diagnostic allclose.
        confidence (float): YOLO class score threshold.
        nms_iou (float): Class-aware nonmax suppression threshold.
        match_iou (float): Minimum IoU for class-aware agreement matching.
        max_detections (int): Cap retained YOLO detections.
    """

    mode: Literal["numeric", "classification", "yolo11_raw"] = "numeric"
    rtol: float = Field(default=0.01, ge=0)
    atol: float = Field(default=0.001, ge=0)
    confidence: float = Field(default=0.25, ge=0, le=1)
    nms_iou: float = Field(default=0.45, ge=0, le=1)
    match_iou: float = Field(default=0.5, ge=0, le=1)
    max_detections: int = Field(default=300, gt=0)


class PacketArrayComparison(_Comparison):
    """Report numerical drift and optional task-specific output agreement.

    This never calls a model, changes packets, or asserts quantized output equality.
    Detection agreement compares to a baseline, not annotated ground truth.
    """

    AttributesBaseModel = PacketArrayComparisonAttributes
    attributes: PacketArrayComparisonAttributes
    UIProperties = UIPropertiesMetadata(category="Benchmarking", output_type=OutputTypes.MULTIMODAL,
                                       tags=["benchmark", "comparison", "accuracy"])

    def execute(self, container: DataContainer) -> DataContainer:
        ref, cand, out = self.paths(container)
        a = self.attributes
        report = compare_snapshots(
            ref, cand, mode=a.mode, rtol=a.rtol, atol=a.atol, confidence=a.confidence,
            nms=a.nms_iou, match_iou=a.match_iou, max_detections=a.max_detections,
            allow_unverified=a.allow_unverified_workload,
        )
        return self.publish(container, out, report)

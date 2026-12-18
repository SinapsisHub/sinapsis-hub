"""Common lifecycle for dedicated model-conversion Templates."""
from pathlib import Path
from typing import ClassVar

from pydantic import Field, model_validator
from sinapsis.data_transport import DataContainer, FilePacket
from sinapsis.template import Template, TemplateAttributes, TemplateAttributeType

from sinapsis_framework_converter.schemas import BackendOptions, ConversionArtifact, ConversionPolicy
from sinapsis_framework_converter.service import ensure_converted


class FrameworkConverterAttributes(TemplateAttributes):
    """Source, destination and conversion policy shared by conversion Templates.

    Attributes:
        model_path (Path | None): Trusted local source artifact. Mutually exclusive with source_file_index.
        source_file_index (int | None): Index of the upstream FilePacket containing the local artifact path.
        output_path (Path): Destination file or directory.
        conversion_policy (ConversionPolicy): Convert once if missing by default; production may require existing output.
    """

    model_path: Path | None = None
    source_file_index: int | None = Field(default=None, ge=0)
    output_path: Path
    conversion_policy: ConversionPolicy = ConversionPolicy.IF_MISSING

    @model_validator(mode="after")
    def validate_source(self) -> "FrameworkConverterAttributes":
        if (self.model_path is None) == (self.source_file_index is None):
            # Deployment-only use can omit the source entirely.
            if not (self.conversion_policy == ConversionPolicy.REQUIRE_EXISTING and self.model_path is None):
                raise ValueError("Specify exactly one of model_path and source_file_index")
        return self


class FrameworkConverterBase(Template):
    """Convert once per source per run and publish a JSON-compatible artifact reference.

    The first call may block during conversion. Repeated containers reuse the result.
    Other modalities and generic data are preserved. A new upstream path or revision triggers a new
    conversion; fixed sources are immutable for the run. Reset clears retained state.
    """

    AttributesBaseModel = FrameworkConverterAttributes
    attributes: FrameworkConverterAttributes
    route: ClassVar[str]

    def __init__(self, attributes: TemplateAttributeType) -> None:
        super().__init__(attributes)
        self._artifact: ConversionArtifact | None = None
        self._source: Path | None = None
        self._source_revision: str | None = None

    def conversion_args(self) -> BackendOptions:
        """Return the concrete Template's validated backend arguments."""
        raise NotImplementedError

    def execute(self, container: DataContainer) -> DataContainer:
        """Convert the source, preserving the container and publishing under instance_name."""
        source = self.attributes.model_path
        revision = self._source_revision
        index = self.attributes.source_file_index
        if index is not None:
            if index >= len(container.files):
                raise ValueError(f"Missing source FilePacket at index {index}")
            source = Path(container.files[index].content)
            if not source.exists():
                raise FileNotFoundError(source)
            stat = source.stat()
            revision = f"{stat.st_mtime_ns}:{stat.st_size}"
        source = source.resolve() if source is not None else None
        if self._artifact is None or source != self._source or revision != self._source_revision:
            self.logger.info(f"Converting {source} using {self.route}")
            artifact = ensure_converted(self.route, source, self.attributes.output_path,
                                        self.conversion_args(), self.attributes.conversion_policy)
            self._artifact, self._source, self._source_revision = artifact, source, revision
            self.logger.info(f"Conversion artifact: {artifact.path}")
        if not self._artifact.path.exists():
            raise FileNotFoundError(f"Retained conversion artifact disappeared: {self._artifact.path}")
        # A path is a local artifact reference, not a transfer of model bytes.
        if not any(p.source == self.instance_name and Path(p.content) == self._artifact.path for p in container.files):
            container.files.append(FilePacket(content=str(self._artifact.path), source=self.instance_name))
        # Keep structured diagnostics only, not a required downstream data-plane key.
        self._set_generic_data(container, self._artifact.model_dump(mode="json"))
        return container

    def reset_state(self, template_name: str | None = None) -> None:
        """Clear retained run state without releasing unrelated framework resources."""
        self._artifact = None
        self._source = None
        self._source_revision = None
        super().reset_state(template_name)

"""ONNX export Template contract tests."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError


from conftest import metadata
from sinapsis.data_transport import DataContainer

from sinapsis_glassbox_yolo.templates import glassbox_yolo_export as export_module
from sinapsis_glassbox_yolo.templates.glassbox_yolo_export import (
    GlassboxYOLOExport,
    GlassboxYOLOExportAttributes,
)


def test_export_config() -> None:
    with pytest.raises(ValidationError):
        GlassboxYOLOExportAttributes(weights="yolo11s", output="model.pt")


def test_export_upstream_checkpoint(
    monkeypatch: pytest.MonkeyPatch, checkpoint: str, tmp_path: Path
) -> None:
    calls = []
    output = tmp_path / "model.onnx"

    def load(source, **kwargs):
        assert source == checkpoint

        def export(**options):
            calls.append(options)
            output.touch()
            return output

        return SimpleNamespace(checkpoint=Path(checkpoint), export=export)

    monkeypatch.setattr(export_module.GlassboxYOLO, "from_pretrained", load)
    template = GlassboxYOLOExport(
        {"metadata": metadata("export"), "weights_generic_key": "Train", "output": str(output)}
    )
    container = DataContainer(generic_data={"Train": {"best_model": checkpoint}})
    assert template.execute(container) is container
    template.execute(DataContainer())
    assert len(calls) == 1 and calls[0]["output"] == str(output)
    assert container.generic_data["export"]["onnx_model"] == str(output)

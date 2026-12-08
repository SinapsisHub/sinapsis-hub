"""The shipped example Agents must pass the canonical builder and match each Template's attribute model."""

from pathlib import Path

import pytest
import yaml

from sinapsis.agent import generic_agent_schema_builder

from sinapsis_glassbox_yolo import templates
from sinapsis_glassbox_yolo.templates.glassbox_yolo_export import GlassboxYOLOExportAttributes
from sinapsis_glassbox_yolo.templates.glassbox_yolo_inference import GlassboxYOLOInferenceAttributes
from sinapsis_glassbox_yolo.templates.glassbox_yolo_train import GlassboxYOLOTrainAttributes
from sinapsis_glassbox_yolo.templates.glassbox_yolo_val import GlassboxYOLOValAttributes

CONFIG_DIR = Path(templates.__file__).parents[1] / "configs"
CONFIGS = sorted(CONFIG_DIR.glob("*.yaml"))
ATTRIBUTE_MODELS = {
    "GlassboxYOLOExport": GlassboxYOLOExportAttributes,
    "GlassboxYOLOTrain": GlassboxYOLOTrainAttributes,
    "GlassboxYOLOVal": GlassboxYOLOValAttributes,
    "GlassboxYOLOInference": GlassboxYOLOInferenceAttributes,
}


def load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_every_template_has_an_example_config() -> None:
    used = {t["class_name"] for path in CONFIGS for t in load(path)["templates"]}
    assert set(ATTRIBUTE_MODELS) <= used


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_config_is_accepted_by_the_canonical_builder(path: Path) -> None:
    config = load(path)

    schema = generic_agent_schema_builder(config)

    order = [t.template_name for t in schema.sorted_templates]
    assert order.index("InputTemplate") == 0
    for template in config["templates"]:
        if template.get("template_input"):
            assert order.index(template["template_input"]) < order.index(template["template_name"])


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_config_attributes_satisfy_the_attribute_models(path: Path) -> None:
    for template in load(path)["templates"]:
        model = ATTRIBUTE_MODELS.get(template["class_name"])
        if model is not None:
            model(**template["attributes"])


def test_chained_config_points_at_the_training_template() -> None:
    config = load(CONFIG_DIR / "glassbox_yolo_train_val_inference.yaml")
    names = {
        t["template_name"] for t in config["templates"] if t["class_name"] == "GlassboxYOLOTrain"
    }
    consumers = [
        t
        for t in config["templates"]
        if t["class_name"] in ("GlassboxYOLOVal", "GlassboxYOLOInference", "GlassboxYOLOExport")
    ]

    assert len(consumers) == 3
    assert all(t["attributes"]["weights_generic_key"] in names for t in consumers)

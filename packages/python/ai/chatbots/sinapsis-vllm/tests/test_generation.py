"""Actual model generation using canonical text-to-conversation composition."""
import asyncio
import json
import os
from pathlib import Path
from importlib.resources import files

import pytest
import yaml


@pytest.mark.integration
@pytest.mark.parametrize("config", ['batch_text_completion.yaml', 'multimodal.yaml', 'streaming.yaml', 'structured_outputs.yaml', 'text_completion.yaml'])
def test_local_model_generation(config):
    if os.getenv("SINAPSIS_TEST_PACKAGE") not in ('sinapsis-vllm', 'sinapsis_vllm'):
        pytest.skip("Select a real model environment with SINAPSIS_TEST_PACKAGE")
    from sinapsis.data_transport import DataContainer, TextPacket, ImagePacket
    from sinapsis.template import TemplateMetadata
    from sinapsis_chatbots_base.templates.text_to_llm_conversation import TextToLLMConversation
    from sinapsis_vllm import templates

    data = yaml.safe_load(files("sinapsis_vllm").joinpath("configs", config).read_text())
    item = data["templates"][-1]; attrs = item["attributes"]
    root = Path(os.getenv("SINAPSIS_TEST_FIXTURES", ".")).resolve()
    multi = item["class_name"] == "vLLMMultiModal"
    selected = os.getenv("SINAPSIS_TEST_VLM_MODEL" if multi else "SINAPSIS_TEST_MODEL")
    model_path = Path(selected) if selected else root / attrs["init_args"]["llm_model_name"]
    if "sinapsis_vllm" == "sinapsis_litert_lm" and not model_path.exists() and not selected:
        matches = list((root / "artifacts/gemma-litert").rglob("*.litertlm"))
        if len(matches) == 1:
            model_path = matches[0]
    attrs["init_args"]["llm_model_name"] = str(model_path.resolve(strict=True))
    attrs["init_args"].update(json.loads(os.getenv("SINAPSIS_TEST_OPTIONS", "{}")))
    attrs["metadata"] = TemplateMetadata(template_instance_name="Generate", agent_name="test")
    prompts = [TextPacket(content=x["attributes"]["text"]) for x in data["templates"] if x["class_name"] == "TextInput"]
    container = DataContainer(texts=prompts)
    if multi:
        import cv2
        image = cv2.imread(str(root / "images/yolo/sample.png"))
        assert image is not None
        container.images.append(ImagePacket(content=image))
    prepare = TextToLLMConversation({"mode": "per_text_packet" if "Batch" in item["class_name"] else "single",
        "metadata": TemplateMetadata(template_instance_name="Prompt", agent_name="test")})
    assert prepare.execute(container) is container
    assert len(container.llm_conversations) == (len(prompts) if "Batch" in item["class_name"] else 1)
    async def stream(model):
        events = [event async for event in model.async_execute(container)]
        assert events and events[-1] is container
    async def execute():
        model = getattr(templates, item["class_name"])(attrs)
        try:
            if "Streaming" in item["class_name"]:
                await stream(model)
            else:
                assert model.execute(container) is container
            for packet in container.llm_conversations:
                assert packet.response and str(packet.response).strip()
            assert all(a is b for a,b in zip(container.texts, prompts, strict=True))
        finally:
            model._shut_down()
    if "Streaming" in item["class_name"]:
        asyncio.run(execute())
    else:
        model = getattr(templates, item["class_name"])(attrs)
        try:
            assert model.execute(container) is container
            assert all(packet.response and str(packet.response).strip() for packet in container.llm_conversations)
            assert all(a is b for a,b in zip(container.texts, prompts, strict=True))
        finally:
            model._shut_down()

"""Check packet-native generation independently of native model SDKs."""
import asyncio
from collections.abc import Generator
from typing import Any

import pytest

pytest.importorskip("sinapsis_chatbots_base")

from sinapsis.data_transport import DataContainer, LLMConversationPacket, TextPacket
from sinapsis.template import TemplateMetadata
from sinapsis_inference_base.text import LocalTextGeneration, LocalTextStream, TextResult


class FakeTextGeneration(LocalTextGeneration):
    """Deterministic backend for the packet and metadata contract."""

    provider = "test"

    def init_llm_model(self) -> Any:
        """Return a persistent mock model."""
        return object()

    def generate(self, messages: list[dict[str, Any]]) -> TextResult:
        """Return a known result."""
        assert messages[-1]["content"] == "Hello"
        return TextResult("Hi there", 3, 2)


class FakeStream(LocalTextStream, FakeTextGeneration):
    """Emit actual distinct test deltas."""

    def events(self, messages: list[dict[str, Any]]) -> Generator[TextResult, None, None]:
        """Emit two deltas and measured token counts."""
        assert messages[-1]["content"] == "Hello"
        yield TextResult("Hi ")
        yield TextResult("there")
        yield TextResult("", 3, 2)


@pytest.mark.parametrize("stream", [False, True])
def test_conversation_contract(stream: bool) -> None:
    """Reuse a loaded backend, preserve packet identities and publish real counts."""
    cls = FakeStream if stream else FakeTextGeneration
    model = cls({"metadata":TemplateMetadata(template_instance_name="Generate",agent_name="test"),
                 "init_args":{"llm_model_name":"fixture"}})
    original = TextPacket(content="unrelated")
    packet = LLMConversationPacket(content="Hello")
    container = DataContainer(texts=[original], llm_conversations=[packet])
    loaded = model.llm
    if stream:
        async def check() -> None:
            events = [item async for item in model.async_execute(container)]
            assert events[-1] is container
            assert [item.llm_conversations[0].response for item in events[:-1]] == ["Hi ", "there"]

        asyncio.run(check())
    else:
        assert model.execute(container) is container
    assert model.llm is loaded
    assert container.texts[0] is original and container.llm_conversations[0] is packet
    assert packet.response == "Hi there"
    assert packet.usage.total_tokens == 5
    assert not packet.termination.is_partial
    model._shut_down()

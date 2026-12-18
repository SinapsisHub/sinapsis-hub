"""Local LiteRT-LM inference using the native Python API."""
from collections.abc import AsyncGenerator
from typing import Any, Literal

from pydantic import Field
from sinapsis.data_transport import DataContainer, LLMConversationPacket, LLMProviderInfo, LLMTermination
from sinapsis.template import OutputTypes, UIPropertiesMetadata
from sinapsis_chatbots_base.helpers.schemas import LLMCompletionArgs, LLMInitArgs
from sinapsis_chatbots_base.helpers.tags import Tags
from sinapsis_chatbots_base.templates.llm_template_base import LLMTemplateBase, LLMTemplateBaseAttributes
from sinapsis_chatbots_base.templates.llm_streaming_base import LLMStreamingTemplateBase
from pathlib import Path
from contextlib import contextmanager

class InitArgs(LLMInitArgs):
    """LiteRT-LM engine options.

    Attributes:
        backend (Literal): Target accelerator.
    """
    backend: Literal["CPU", "GPU", "NPU"] = "CPU"


class CompletionArgs(LLMCompletionArgs):
    """LiteRT-LM output limit. Sampling uses model defaults.

    Attributes:
        max_tokens (int): Maximum generated tokens.
    """
    max_tokens: int = Field(default=256, ge=1)


class Attributes(LLMTemplateBaseAttributes):
    """Typed runtime and generation arguments.

    Attributes:
        init_args (InitArgs): Model initialization settings.
        completion_args (CompletionArgs): Generation settings.
    """

    init_args: InitArgs
    completion_args: CompletionArgs = Field(default_factory=CompletionArgs)


class LiteRTLMTextGeneration(LLMTemplateBase):
    """Generate responses in existing LLMConversationPackets; keep model resident.

    Each request uses packet-provided messages, not hidden conversation history.
    No Torch-specific global cache cleanup. No structured-output guarantee.
    """

    AttributesBaseModel = Attributes
    attributes: AttributesBaseModel
    UIProperties = UIPropertiesMetadata(category="Chatbots", output_type=OutputTypes.TEXT,
        tags=[Tags.CHATBOTS, Tags.LLM, Tags.TEXT_COMPLETION, Tags.TEXT])

    def build_backend_payload(self, llm_conversation: LLMConversationPacket, container: DataContainer | None = None) -> list[dict[str, Any]]:
        """Reuse canonical message/context construction."""
        return self.build_messages(llm_conversation, container=container)

    def init_llm_model(self) -> Any:
        import litert_lm
        path = Path(self.attributes.init_args.llm_model_name)
        if not path.is_file() or path.suffix != ".litertlm":
            raise FileNotFoundError("Provide a local .litertlm artifact")
        ctx = litert_lm.Engine(str(path), backend=getattr(litert_lm.Backend, self.attributes.init_args.backend)())
        engine = ctx.__enter__()
        self._engine_context = ctx
        return engine


    @contextmanager
    def _conversation(self, messages: list[dict[str, Any]]):
        if self.llm is None:
            raise RuntimeError("LiteRT-LM engine closed")
        args = self.attributes.completion_args
        if args.response_format.is_structured() or any(v is not None for v in (args.temperature,args.top_p,args.top_k)):
            raise ValueError("This LiteRT-LM integration uses the artifact's native sampling defaults")
        if not messages or messages[-1].get("role") != "user":
            raise ValueError("Expected a final user message")
        with self.llm.create_conversation(messages=messages[:-1], max_output_tokens=args.max_tokens,
                                          automatic_tool_calling=False) as conversation:
            yield conversation, messages[-1]


    @staticmethod
    def _text(message: Any) -> str:
        return "".join(item["text"] for item in message.get("content", []) if item.get("type") == "text")


    def invoke_backend(self, payload: Any, llm_conversation: LLMConversationPacket) -> str:
        _ = llm_conversation
        with self._conversation(payload) as (conversation, message):
            return self._text(conversation.send_message(message))


    def update_packet_from_response(self, llm_conversation: LLMConversationPacket, response: Any) -> None:
        llm_conversation.response = response
        llm_conversation.provider_info = LLMProviderInfo(provider="litert-lm", model_name=self.attributes.init_args.llm_model_name)
        llm_conversation.termination = LLMTermination(is_partial=False)


    def _shut_down(self) -> None:
        if self.llm is not None:
            self.llm = None
            self._engine_context.__exit__(None, None, None)


    def reset_state(self, template_name: str | None = None) -> None:
        _ = template_name
        self._shut_down()
        self.initialize()


class LiteRTLMStreamingTextGeneration(LLMStreamingTemplateBase, LiteRTLMTextGeneration):
    """Emit token deltas using the canonical Sinapsis streaming lifecycle.

    The native iterator is synchronous; one token step can block the owning worker.
    No unmanaged thread or duplicate scheduler is introduced.
    """

    UIProperties = UIPropertiesMetadata(category="Chatbots", output_type=OutputTypes.TEXT,
        tags=[Tags.CHATBOTS, Tags.LLM, Tags.TEXT_COMPLETION, Tags.TEXT, Tags.STREAMING])

    async def stream_backend(self, payload: Any, llm_conversation: LLMConversationPacket) -> AsyncGenerator[str, None]:
        if llm_conversation.termination is not None and llm_conversation.termination.finish_reason == "cache_hit":
            return
        with self._conversation(payload) as (conversation, message):
            for chunk in conversation.send_message_async(message):
                yield self._text(chunk)

    def aggregate_stream_event(self, aggregated_event: str | None, event: str) -> str:
        return (aggregated_event or "") + event

    def extract_stream_delta(self, event: str) -> str | None:
        return event or None

    def update_partial_packet_from_stream(self, partial_packet: LLMConversationPacket, event: str, delta_text: str) -> None:
        _ = event
        partial_packet.response = delta_text
        partial_packet.provider_info = LLMProviderInfo(provider="litert-lm", model_name=self.attributes.init_args.llm_model_name)
        partial_packet.termination = LLMTermination(is_partial=True)

    def finalize_stream_packet(self, llm_conversation: LLMConversationPacket, aggregated_event: str) -> None:
        self.update_packet_from_response(llm_conversation, aggregated_event)

"""Local MLX-LM inference on Apple Silicon."""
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
import sys
import platform

class InitArgs(LLMInitArgs):
    """MLX local checkpoint configuration."""


class CompletionArgs(LLMCompletionArgs):
    """MLX sampling options.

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


class MLXTextGeneration(LLMTemplateBase):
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
        if sys.platform != "darwin" or platform.machine() != "arm64":
            raise RuntimeError("MLX-LM requires Apple Silicon macOS for this integration")
        from mlx_lm import load
        path = Path(self.attributes.init_args.llm_model_name)
        if not path.is_dir():
            raise FileNotFoundError("Provide a local converted MLX checkpoint")
        return load(str(path), tokenizer_config={"trust_remote_code": False})


    def _events(self, messages: list[dict[str, Any]]):
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        if self.llm is None:
            raise RuntimeError("MLX model closed")
        args = self.attributes.completion_args
        if args.response_format.is_structured():
            raise ValueError("MLX structured output is not supported by this Template")
        model, tokenizer = self.llm
        prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        sampler = make_sampler(temp=args.temperature if args.temperature is not None else 0.0,
                               top_p=args.top_p if args.top_p is not None else 1.0,
                               top_k=args.top_k if args.top_k is not None else 0)
        yield from stream_generate(model, tokenizer, prompt=prompt, max_tokens=args.max_tokens, sampler=sampler)


    def invoke_backend(self, payload: Any, llm_conversation: LLMConversationPacket) -> str:
        _ = llm_conversation
        return "".join(event.text for event in self._events(payload))


    def update_packet_from_response(self, llm_conversation: LLMConversationPacket, response: Any) -> None:
        llm_conversation.response = response
        llm_conversation.provider_info = LLMProviderInfo(provider="mlx", model_name=self.attributes.init_args.llm_model_name)
        llm_conversation.termination = LLMTermination(is_partial=False)


    def _shut_down(self) -> None:
        self.llm = None


    def reset_state(self, template_name: str | None = None) -> None:
        _ = template_name
        self._shut_down()
        self.initialize()


class MLXStreamingTextGeneration(LLMStreamingTemplateBase, MLXTextGeneration):
    """Emit token deltas using the canonical Sinapsis streaming lifecycle.

    The native iterator is synchronous; one token step can block the owning worker.
    No unmanaged thread or duplicate scheduler is introduced.
    """

    UIProperties = UIPropertiesMetadata(category="Chatbots", output_type=OutputTypes.TEXT,
        tags=[Tags.CHATBOTS, Tags.LLM, Tags.TEXT_COMPLETION, Tags.TEXT, Tags.STREAMING])

    async def stream_backend(self, payload: Any, llm_conversation: LLMConversationPacket) -> AsyncGenerator[str, None]:
        from contextlib import closing

        if llm_conversation.termination is not None and llm_conversation.termination.finish_reason == "cache_hit":
            return
        with closing(self._events(payload)) as events:
            for event in events:
                yield event.text

    def aggregate_stream_event(self, aggregated_event: str | None, event: str) -> str:
        return (aggregated_event or "") + event

    def extract_stream_delta(self, event: str) -> str | None:
        return event or None

    def update_partial_packet_from_stream(self, partial_packet: LLMConversationPacket, event: str, delta_text: str) -> None:
        _ = event
        partial_packet.response = delta_text
        partial_packet.provider_info = LLMProviderInfo(provider="mlx", model_name=self.attributes.init_args.llm_model_name)
        partial_packet.termination = LLMTermination(is_partial=True)

    def finalize_stream_packet(self, llm_conversation: LLMConversationPacket, aggregated_event: str) -> None:
        self.update_packet_from_response(llm_conversation, aggregated_event)

import asyncio
from collections.abc import AsyncGenerator
from typing import Any, cast

from sinapsis.data_transport import LLMConversationPacket, LLMProviderInfo, LLMTermination, LLMUsage
from sinapsis.template import OutputTypes, UIPropertiesMetadata
from sinapsis_chatbots_base.helpers.llm_keys import LLMChatKeys, MCPKeys
from sinapsis_chatbots_base.helpers.tags import Tags
from sinapsis_chatbots_base.templates.llm_streaming_base import LLMStreamingTemplateBase
from typing_extensions import override

from sinapsis_llama_cpp.templates.llama_cpp_text_completion import LLaMACPPTextCompletion


class LLaMACPPStreamingTextCompletion(LLMStreamingTemplateBase, LLaMACPPTextCompletion):
    """Stream llama-cpp chat-completion chunks using `LLMConversationPacket`.

    Usage example:

    agent:
      name: my_test_agent
    templates:
    - template_name: InputTemplate
      class_name: InputTemplate
      attributes: {}
    - template_name: StreamingLLaMACPPTextCompletion
      class_name: StreamingLLaMACPPTextCompletion
      template_input: InputTemplate
      attributes:
        init_args:
          llm_model_name: unsloth/Qwen3.5-9B-GGUF
          llm_model_file: Qwen3.5-9B-Q4_K_M.gguf
          n_ctx: 8192
          n_threads: 8
          n_gpu_layers: 12
          chat_format: chatml
          flash_attn_type: -1
        completion_args:
          max_tokens: 4096
          temperature: 0.2
    """

    UIProperties = UIPropertiesMetadata(
        category="LLaMA.cpp",
        output_type=OutputTypes.TEXT,
        tags=[Tags.CHATBOTS, Tags.CONTEXT, Tags.LLAMA, Tags.LLM, Tags.TEXT_COMPLETION, Tags.TEXT, Tags.STREAMING],
    )

    IS_STREAMING = True

    @override
    def invoke_backend(self, payload: Any, llm_conversation: LLMConversationPacket) -> Any:
        """Streaming templates do not use the synchronous backend path.

        Args:
            payload (Any): Unused synchronous payload.
            llm_conversation (LLMConversationPacket): Unused conversation packet.

        Raises:
            NotImplementedError: Always raised for the sync path.
        """
        _ = payload
        _ = llm_conversation
        raise NotImplementedError("Use `async_execute` for StreamingLLaMACPPTextCompletion.")

    async def stream_backend(
        self, payload: Any, llm_conversation: LLMConversationPacket
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Yield llama-cpp stream events for one conversation packet.

        Args:
            payload (Any): Chat messages for the request.
            llm_conversation (LLMConversationPacket): Conversation packet being processed.

        Yields:
            dict[str, Any]: Raw llama-cpp stream chunks.
        """
        _ = llm_conversation
        try:
            stream = await asyncio.to_thread(
                self.create_chat_completion, cast(list[dict[str, Any]], payload), stream=True
            )
        except (AttributeError, IndexError):
            self.clear_model()
            self.clear_memory()
            self.initialize()
            stream = await asyncio.to_thread(
                self.create_chat_completion, cast(list[dict[str, Any]], payload), stream=True
            )

        for event in stream:
            yield cast(dict[str, Any], event)
            await asyncio.sleep(0)

    def aggregate_stream_event(self, aggregated_event: dict[str, Any] | None, event: dict[str, Any]) -> dict[str, Any]:
        """Aggregate llama-cpp stream events.

        Args:
            aggregated_event (dict[str, Any] | None): Aggregated stream result so far.
            event (dict[str, Any]): Current llama-cpp stream event.

        Returns:
            dict[str, Any]: Aggregated stream state.
        """
        delta_text = self.extract_stream_delta(event) or ""
        if aggregated_event is None:
            return {"text": delta_text, "last_event": event}

        aggregated_event["text"] = f"{aggregated_event['text']}{delta_text}"
        aggregated_event["last_event"] = event
        return aggregated_event

    @override
    def extract_stream_delta(self, event: dict[str, Any]) -> str | None:
        """Extract the text delta from one llama-cpp stream event.

        Args:
            event (dict[str, Any]): Current llama-cpp stream event.

        Returns:
            str | None: Text delta, if present.
        """
        choices = event.get(LLMChatKeys.choices)
        if not choices:
            return None

        delta = cast(dict[str, Any], choices[0].get("delta", {}))
        content = delta.get(LLMChatKeys.content)
        return str(content) if content else None

    def update_partial_packet_from_stream(
        self, partial_packet: LLMConversationPacket, event: dict[str, Any], delta_text: str
    ) -> None:
        """Update a partial packet from one llama-cpp stream event.

        Args:
            partial_packet (LLMConversationPacket): Packet clone to mutate.
            event (dict[str, Any]): Current llama-cpp stream event.
            delta_text (str): Text delta extracted from the event.
        """
        choices = event.get(LLMChatKeys.choices) or []
        finish_reason = choices[0].get(MCPKeys.finish_reason) if choices else None

        partial_packet.response = delta_text
        partial_packet.provider_info = LLMProviderInfo(
            provider="llama_cpp", model_name=self.attributes.init_args.llm_model_name
        )
        partial_packet.termination = LLMTermination(finish_reason=finish_reason, is_partial=finish_reason is None)

    def finalize_stream_packet(self, llm_conversation: LLMConversationPacket, aggregated_event: dict[str, Any]) -> None:
        """Finalize one packet from the aggregated llama-cpp stream output.

        Args:
            llm_conversation (LLMConversationPacket): Conversation packet to update.
            aggregated_event (dict[str, Any]): Aggregated stream state.
        """
        last_event = cast(dict[str, Any], aggregated_event["last_event"])
        choices = last_event.get(LLMChatKeys.choices) or []
        finish_reason = choices[0].get(MCPKeys.finish_reason) if choices else None
        usage = cast(dict[str, Any], last_event.get("usage", {}))

        llm_conversation.response = aggregated_event["text"] or None
        llm_conversation.provider_info = LLMProviderInfo(
            provider="llama_cpp", model_name=self.attributes.init_args.llm_model_name
        )
        llm_conversation.termination = LLMTermination(finish_reason=finish_reason, is_partial=False)
        if usage:
            llm_conversation.usage = LLMUsage(
                input_tokens=usage.get("prompt_tokens"),
                output_tokens=usage.get("completion_tokens"),
                total_tokens=usage.get("total_tokens"),
            )

from typing import Any, cast

from llama_cpp import Llama
from llama_cpp.llama_types import CreateChatCompletionResponse
from pydantic import Field
from sinapsis.data_transport import DataContainer, LLMConversationPacket, LLMProviderInfo, LLMTermination, LLMUsage
from sinapsis.template import OutputTypes, UIPropertiesMetadata
from sinapsis_chatbots_base.helpers.llm_keys import LLMChatKeys, MCPKeys
from sinapsis_chatbots_base.helpers.performance import build_client_side_performance, measure_call_latency
from sinapsis_chatbots_base.helpers.tags import Tags
from sinapsis_chatbots_base.templates.llm_runtime_base import LLMRuntimeBase
from sinapsis_chatbots_base.templates.llm_template_base import LLMTemplateBaseAttributes

from sinapsis_llama_cpp.helpers.model_init import init_model
from sinapsis_llama_cpp.helpers.schemas import LLaMACPPCompletionArgs, LLaMACPPInitArgs


class LLaMACPPTextCompletionAttributes(LLMTemplateBaseAttributes):
    """Attributes for llama-cpp text completion templates.

    Attributes:
        init_args (LLaMACPPInitArgs): Llama runtime initialization arguments.
        completion_args (LLaMACPPCompletionArgs): Llama generation arguments.
    """

    init_args: LLaMACPPInitArgs
    completion_args: LLaMACPPCompletionArgs = Field(default_factory=LLaMACPPCompletionArgs)


class LLMRuntimeCPPBase(LLMRuntimeBase):
    @staticmethod
    def clear_memory() -> None:
        import gc

        gc.collect()

    def clear_model(self) -> None:
        """Release the loaded runtime backend, if any."""
        if self.llm is not None:
            self.llm.close()
            self.llm = None


class LLaMACPPTextCompletion(LLMRuntimeCPPBase):
    """Template for llama-cpp text completion using `LLMConversationPacket`.

    Usage example:

    agent:
      name: my_test_agent
    templates:
    - template_name: InputTemplate
      class_name: InputTemplate
      attributes: {}
    - template_name: LLaMACPPTextCompletion
      class_name: LLaMACPPTextCompletion
      template_input: InputTemplate
      attributes:
        init_args:
          llm_model_name: bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF
          llm_model_file: DeepSeek-R1-Distill-Qwen-7B-Q4_K_S.gguf
          n_ctx: 8192
          n_threads: 8
          n_gpu_layers: 15
          flash_attn_type: -1
          seed: 10
        completion_args:
          max_tokens: 4096
          temperature: 0.2
          seed: 10
    """

    UIProperties = UIPropertiesMetadata(
        category="LLaMA.cpp",
        output_type=OutputTypes.TEXT,
        tags=[Tags.CHATBOTS, Tags.CONTEXT, Tags.LLAMA, Tags.LLM, Tags.TEXT_COMPLETION, Tags.TEXT],
    )

    AttributesBaseModel = LLaMACPPTextCompletionAttributes
    attributes: AttributesBaseModel

    def init_llm_model(self) -> Llama:
        """Initialize the llama-cpp runtime.

        Returns:
            Llama: Configured llama-cpp runtime.
        """
        return init_model(
            self.attributes.init_args.llm_model_name,
            self.attributes.init_args.llm_model_file,
            self.attributes.init_args.model_dump(exclude_none=True, exclude={"llm_model_name", "llm_model_file"}),
        )

    def build_completion_kwargs(self) -> dict[str, Any]:
        """Build llama-cpp completion arguments for one request.

        Returns:
            dict[str, Any]: Completion keyword arguments.
        """
        completion_kwargs = self.attributes.completion_args.model_dump(exclude_none=True, exclude={"response_format"})
        completion_kwargs["response_format"] = self.attributes.completion_args.response_format.to_llama_format()
        return completion_kwargs

    def build_backend_payload(
        self, llm_conversation: LLMConversationPacket, container: DataContainer | None = None
    ) -> list[dict[str, Any]]:
        """Build the llama-cpp chat payload.

        Args:
            llm_conversation (LLMConversationPacket): Conversation packet to convert.
            container (DataContainer | None): Optional container holding shared context.

        Returns:
            list[dict[str, Any]]: Chat-completion messages.
        """
        return self.build_messages(llm_conversation, container=container)

    def create_chat_completion(
        self, payload: list[dict[str, Any]], **extra_kwargs: Any
    ) -> CreateChatCompletionResponse:
        """Execute one llama-cpp chat-completion request.

        Args:
            payload (list[dict[str, Any]]): Chat messages for the request.
            **extra_kwargs (Any): Extra request arguments such as `stream`.

        Returns:
            CreateChatCompletionResponse: Raw llama-cpp response.
        """
        if self.llm is None:
            raise RuntimeError("LLaMA CPP LLM client is not initialized.")
        completion_kwargs = self.build_completion_kwargs()
        completion_kwargs.update(extra_kwargs)
        return cast(
            CreateChatCompletionResponse, self.llm.create_chat_completion(messages=payload, **completion_kwargs)
        )

    def invoke_backend(self, payload: Any, llm_conversation: LLMConversationPacket) -> CreateChatCompletionResponse:
        """Invoke llama-cpp for one conversation packet.

        Args:
            payload (Any): Chat payload for llama-cpp.
            llm_conversation (LLMConversationPacket): Conversation packet being processed.

        Returns:
            CreateChatCompletionResponse: Raw llama-cpp response.
        """
        self.logger.debug(f"LLaMA.cpp request payload: {payload}")
        try:
            response, latency_seconds = measure_call_latency(
                self.create_chat_completion, cast(list[dict[str, Any]], payload)
            )
        except (AttributeError, IndexError):
            self.clear_model()
            self.clear_memory()
            self.initialize()
            response, latency_seconds = measure_call_latency(
                self.create_chat_completion, cast(list[dict[str, Any]], payload)
            )

        llm_conversation.performance = build_client_side_performance(
            llm_conversation.performance, latency_seconds=latency_seconds
        )
        return response

    @staticmethod
    def extract_choice(response: CreateChatCompletionResponse) -> dict[str, Any] | None:
        """Extract the first choice from a llama-cpp response.

        Args:
            response (CreateChatCompletionResponse): Raw llama-cpp response.

        Returns:
            dict[str, Any] | None: First choice when present.
        """
        choices = response.get(LLMChatKeys.choices)
        if not choices:
            return None
        return cast(dict[str, Any], choices[0])

    def extract_response_text(self, response: CreateChatCompletionResponse) -> str | None:
        """Extract assistant text from a llama-cpp response.

        Args:
            response (CreateChatCompletionResponse): Raw llama-cpp response.

        Returns:
            str | None: Assistant response text.
        """
        choice = self.extract_choice(response)
        if choice is None:
            return None

        message = cast(dict[str, Any], choice.get(LLMChatKeys.message, {}))
        content = message.get(LLMChatKeys.content)
        return str(content) if content is not None else None

    def update_packet_metadata(
        self,
        llm_conversation: LLMConversationPacket,
        response: CreateChatCompletionResponse,
        *,
        is_partial: bool = False,
    ) -> None:
        """Update provider metadata fields from a llama-cpp response.

        Args:
            llm_conversation (LLMConversationPacket): Conversation packet to update.
            response (CreateChatCompletionResponse): Raw llama-cpp response.
            is_partial (bool): Whether the assistant turn is still incomplete.
        """
        choice = self.extract_choice(response)
        if choice is None:
            return

        usage = cast(dict[str, Any], response.get("usage", {}))
        llm_conversation.provider_info = LLMProviderInfo(
            provider="llama_cpp", model_name=self.attributes.init_args.llm_model_name
        )
        llm_conversation.termination = LLMTermination(
            finish_reason=choice.get(MCPKeys.finish_reason), stop_reason=None, is_partial=is_partial
        )
        output_tokens = usage.get("completion_tokens")
        llm_conversation.usage = LLMUsage(
            input_tokens=usage.get("prompt_tokens"), output_tokens=output_tokens, total_tokens=usage.get("total_tokens")
        )
        llm_conversation.performance = build_client_side_performance(
            llm_conversation.performance, output_tokens=output_tokens
        )

    def update_packet_from_response(self, llm_conversation: LLMConversationPacket, response: Any) -> None:
        """Update a packet from a llama-cpp response.

        Args:
            llm_conversation (LLMConversationPacket): Conversation packet to update.
            response (Any): Raw llama-cpp response.
        """
        if not isinstance(response, dict):
            return

        llm_conversation.response = self.extract_response_text(cast(CreateChatCompletionResponse, response))
        self.update_packet_metadata(llm_conversation, cast(CreateChatCompletionResponse, response))

    def _shut_down(self) -> None:
        """Close the llama-cpp runtime explicitly."""
        if self.llm is not None:
            self.llm.close()
        self.clear_model()
        self.clear_memory()

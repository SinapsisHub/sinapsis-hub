import json
from typing import Any, cast

from llama_cpp.llama_types import CreateChatCompletionResponse
from sinapsis.data_transport import DataContainer, LLMConversationPacket, LLMTermination, LLMToolCall, LLMToolResult
from sinapsis.logging import sinapsis_logger
from sinapsis.template import OutputTypes, UIPropertiesMetadata
from sinapsis_chatbots_base.helpers.llm_conversation import (
    build_chat_message,
    build_packet_message,
    combine_assistant_responses,
    is_partial_llm_turn,
    normalize_tool_definition,
)
from sinapsis_chatbots_base.helpers.llm_keys import LLMChatKeys, MCPKeys
from sinapsis_chatbots_base.helpers.tags import Tags

from sinapsis_llama_cpp.helpers.keys import LLaMACPPModelKeys
from sinapsis_llama_cpp.helpers.mcp_constants import MCPConstants
from sinapsis_llama_cpp.helpers.mcp_helpers import (
    build_tool_description,
    extract_text_content,
    extract_tool_calls_from_content,
    format_json_content,
    make_tools_llama_compatible,
)
from sinapsis_llama_cpp.templates.llama_cpp_text_completion import LLaMACPPTextCompletion


class LLaMACPPTextCompletionWithMCP(LLaMACPPTextCompletion):
    """Run llama-cpp chat completion with packet-native MCP tool support.

    Usage example:

    agent:
      name: my_test_agent
    templates:
    - template_name: InputTemplate
      class_name: InputTemplate
      attributes: {}
    - template_name: LLaMACPPTextCompletionWithMCP
      class_name: LLaMACPPTextCompletionWithMCP
      template_input: InputTemplate
      attributes:
        init_args:
          llm_model_name: bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF
          llm_model_file: DeepSeek-R1-Distill-Qwen-7B-Q4_K_S.gguf
          chat_format: chatml-function-calling
          n_ctx: 8192
          n_threads: 8
          n_gpu_layers: 15
        completion_args:
          max_tokens: 2048
          temperature: 0.2
        max_tool_retries: 3
        add_tool_to_prompt: true
    """

    UIProperties = UIPropertiesMetadata(
        category="LLaMA.cpp",
        output_type=OutputTypes.TEXT,
        tags=[Tags.CHATBOTS, Tags.CONTEXT, Tags.LLAMA, Tags.LLM, Tags.TEXT_COMPLETION, Tags.TEXT, Tags.MCP],
    )

    class AttributesBaseModel(LLaMACPPTextCompletion.AttributesBaseModel):
        """Attributes for llama-cpp MCP templates.

        Attributes:
            init_args (LLaMACPPInitArgs): Llama runtime initialization arguments.
            completion_args (LLaMACPPCompletionArgs): Llama generation arguments.
            max_tool_retries (int): Maximum consecutive tool failures before stopping the loop.
            add_tool_to_prompt (bool): Whether to append tool descriptions to the system prompt.
        """

        max_tool_retries: int = 3
        add_tool_to_prompt: bool = True

    attributes: AttributesBaseModel

    def __init__(self, attributes: Any) -> None:
        super().__init__(attributes)
        self.has_pending_tool_calls = False
        self.tool_failure_counts: dict[str, int] = {}

    def _build_tool_guidance(self, llm_conversation: LLMConversationPacket) -> str:
        """Build the tool instructions appended to the system prompt.

        Args:
            llm_conversation (LLMConversationPacket): Conversation packet being processed.

        Returns:
            str: Tool guidance text for the current request.
        """
        tools_section = "\n\n# Available Tools\n"
        for tool in self.build_available_tools(llm_conversation):
            tools_section += build_tool_description(tool)
        return f"{tools_section}{MCPConstants.TOOL_USAGE_GUIDELINES}"

    def build_system_message(self, llm_conversation: LLMConversationPacket) -> dict[str, Any] | None:
        """Build the system message, optionally appending tool instructions.

        Args:
            llm_conversation (LLMConversationPacket): Conversation packet to convert.

        Returns:
            dict[str, Any] | None: System message for the current request.
        """
        system_message = super().build_system_message(llm_conversation)
        if not self.attributes.add_tool_to_prompt or not llm_conversation.tools:
            return system_message

        tool_guidance = self._build_tool_guidance(llm_conversation)
        if system_message is None:
            return build_chat_message(LLMChatKeys.system_value, f"{MCPConstants.DEFAULT_SYSTEM_PROMPT}{tool_guidance}")

        system_message[LLMChatKeys.content] = f"{system_message[LLMChatKeys.content]}{tool_guidance}"
        return system_message

    @staticmethod
    def build_available_tools(llm_conversation: LLMConversationPacket) -> list[dict[str, Any]]:
        """Build llama-cpp compatible tools for the current request.

        Args:
            llm_conversation (LLMConversationPacket): Conversation packet being processed.

        Returns:
            list[dict[str, Any]]: llama-cpp compatible tools.
        """
        return make_tools_llama_compatible([normalize_tool_definition(tool) for tool in llm_conversation.tools])

    def build_history_messages(self, llm_conversation: LLMConversationPacket) -> list[dict[str, Any]]:
        """Build history messages, preserving native tool-call metadata when present.

        Args:
            llm_conversation (LLMConversationPacket): Conversation packet to convert.

        Returns:
            list[dict[str, Any]]: History messages for llama-cpp.
        """
        messages: list[dict[str, Any]] = []
        for message in llm_conversation.messages:
            chat_message = self.build_message_dict(message)
            if message.metadata:
                tool_calls = message.metadata.get(MCPKeys.tool_calls)
                tool_call_id = message.metadata.get(MCPKeys.tool_call_id)
                if tool_calls:
                    chat_message[MCPKeys.tool_calls] = tool_calls
                if tool_call_id:
                    chat_message[MCPKeys.tool_call_id] = tool_call_id
            messages.append(chat_message)
        return messages

    def build_tool_messages(self, llm_conversation: LLMConversationPacket) -> list[dict[str, Any]]:
        """Build tool-result messages for the current turn.

        Args:
            llm_conversation (LLMConversationPacket): Conversation packet to convert.

        Returns:
            list[dict[str, Any]]: Tool-result messages for llama-cpp.
        """
        if not llm_conversation.tool_results:
            return []

        if self.attributes.init_args.chat_format == LLaMACPPModelKeys.chatml_function_calling:
            return self._format_as_tool_messages(llm_conversation.tool_results)
        return self._format_as_user_messages(llm_conversation.tool_results)

    def build_current_turn_messages(
        self, llm_conversation: LLMConversationPacket, container: DataContainer | None = None
    ) -> list[dict[str, Any]]:
        """Build the current turn, suppressing the user prompt on resumed tool turns.

        Args:
            llm_conversation (LLMConversationPacket): Conversation packet being processed.
            container (DataContainer | None): Optional container holding shared context.

        Returns:
            list[dict[str, Any]]: Current-turn messages for llama-cpp.
        """
        if is_partial_llm_turn(llm_conversation):
            return []
        return super().build_current_turn_messages(llm_conversation, container)

    @staticmethod
    def _format_as_tool_messages(tool_results: list[LLMToolResult]) -> list[dict[str, Any]]:
        """Format tool results as native `tool` messages.

        Args:
            tool_results (list[LLMToolResult]): Tool execution results.

        Returns:
            list[dict[str, Any]]: Native tool-role messages.
        """
        messages: list[dict[str, Any]] = []
        for tool_result in tool_results:
            text_content = format_json_content(extract_text_content(tool_result.content))
            if tool_result.is_error:
                text_content = f"{MCPConstants.TOOL_CALL_FAILED_PREFIX}{text_content}"
            message: dict[str, Any] = {LLMChatKeys.role: MCPKeys.tool, LLMChatKeys.content: text_content}
            if tool_result.tool_call_id:
                message[MCPKeys.tool_call_id] = tool_result.tool_call_id
            messages.append(message)
        return messages

    @staticmethod
    def _format_as_user_messages(tool_results: list[LLMToolResult]) -> list[dict[str, Any]]:
        """Format tool results as user messages for non-native tool calling.

        Args:
            tool_results (list[LLMToolResult]): Tool execution results.

        Returns:
            list[dict[str, Any]]: User-role tool-result messages.
        """
        messages: list[dict[str, Any]] = []
        for tool_result in tool_results:
            text_content = format_json_content(extract_text_content(tool_result.content))
            if len(text_content) > 1500:
                text_content = text_content[:1500]

            tool_call_id = tool_result.tool_call_id or tool_result.name
            if tool_result.is_error:
                content = f"{MCPConstants.TOOL_RESULT_PREFIX}{tool_call_id}{MCPConstants.FAILED_SUFFIX}{text_content}"
            else:
                content = f"{MCPConstants.TOOL_RESULT_PREFIX}{tool_call_id}: {text_content}"
            messages.append(build_chat_message(LLMChatKeys.user_value, content))
        return messages

    def create_chat_completion(self, payload: list[dict[str, Any]], **extra_kwargs: Any) -> Any:
        """Execute one llama-cpp chat-completion request with MCP tool support.

        Args:
            payload (list[dict[str, Any]]): Chat messages for the request.
            **extra_kwargs (Any): Additional llama-cpp request arguments.

        Returns:
            Any: Raw llama-cpp response.
        """
        if self.llm is None:
            raise RuntimeError("LLaMA CPP LLM client is not initialized.")
        tools = extra_kwargs.pop(MCPKeys.tools, None)
        completion_kwargs = self.build_completion_kwargs()
        completion_kwargs.update(extra_kwargs)
        if tools is not None:
            completion_kwargs[MCPKeys.tools] = tools
            completion_kwargs["tool_choice"] = "auto"

        return self.llm.create_chat_completion(messages=payload, **completion_kwargs)

    def invoke_backend(self, payload: Any, llm_conversation: LLMConversationPacket) -> Any:
        """Invoke llama-cpp with packet-native tool definitions.

        Args:
            payload (Any): Chat payload for llama-cpp.
            llm_conversation (LLMConversationPacket): Conversation packet being processed.

        Returns:
            Any: Raw llama-cpp response.
        """
        tools = self.build_available_tools(llm_conversation)
        request_kwargs: dict[str, Any] = {}
        if tools and self.attributes.init_args.chat_format == LLaMACPPModelKeys.chatml_function_calling:
            request_kwargs[MCPKeys.tools] = tools

        try:
            return self.create_chat_completion(cast(list[dict[str, Any]], payload), **request_kwargs)
        except (AttributeError, IndexError):
            self.clear_model()
            self.clear_memory()
            self.initialize()
            return self.create_chat_completion(cast(list[dict[str, Any]], payload), **request_kwargs)

    @staticmethod
    def _parse_native_tool_arguments(arguments: Any) -> dict[str, Any]:
        """Parse llama-cpp native tool-call arguments safely.

        Args:
            arguments (Any): Raw tool arguments returned by llama-cpp.

        Returns:
            dict[str, Any]: Parsed argument dictionary. Malformed inputs degrade to `{}`.
        """
        if isinstance(arguments, dict):
            return arguments

        if isinstance(arguments, str):
            if not arguments.strip() or arguments.strip() in {"{}", "null", "None"}:
                return {}
            try:
                parsed_arguments = json.loads(arguments)
            except json.JSONDecodeError as exc:
                sinapsis_logger.warning(f"Failed to parse native tool arguments: {arguments}. Error: {exc}")
                return {}
            if isinstance(parsed_arguments, dict):
                return parsed_arguments
            return {}

        return {}

    @classmethod
    def _extract_native_tool_calls(cls, message: dict[str, Any]) -> list[LLMToolCall]:
        """Extract native tool calls from a llama-cpp assistant message.

        Args:
            message (dict[str, Any]): Assistant message from llama-cpp.

        Returns:
            list[LLMToolCall]: Structured tool calls.
        """
        tool_calls = cast(list[dict[str, Any]], message.get(MCPKeys.tool_calls, []))
        parsed: list[LLMToolCall] = []
        for tool_call in tool_calls:
            function = cast(dict[str, Any], tool_call.get(MCPKeys.function, {}))
            tool_name = function.get(MCPKeys.name)
            if not isinstance(tool_name, str) or not tool_name:
                continue
            parsed.append(
                LLMToolCall(
                    name=tool_name,
                    arguments=cls._parse_native_tool_arguments(function.get(MCPKeys.arguments, {})),
                    id=tool_call.get(MCPKeys.tool_id),
                )
            )
        return parsed

    @staticmethod
    def _extract_text_tool_calls(response_text: str | None) -> list[LLMToolCall]:
        """Extract tool calls from assistant text using the fallback parser.

        Args:
            response_text (str | None): Assistant text returned by llama-cpp.

        Returns:
            list[LLMToolCall]: Parsed tool calls.
        """
        if not response_text:
            return []

        extracted = extract_tool_calls_from_content(response_text) or []
        return [
            LLMToolCall(
                name=tool_call[MCPKeys.tool_name],
                arguments=tool_call[MCPKeys.args],
                id=tool_call.get(MCPKeys.tool_use_id),
            )
            for tool_call in extracted
        ]

    @staticmethod
    def _build_assistant_message_metadata(
        tool_calls: list[LLMToolCall], native_tool_calls: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Build assistant metadata used to reconstruct native tool-calling history.

        Args:
            tool_calls (list[LLMToolCall]): Parsed tool calls for the packet.
            native_tool_calls (list[dict[str, Any]]): Raw native tool-call payloads.

        Returns:
            dict[str, Any]: Metadata persisted on the packet.
        """
        if native_tool_calls:
            return {MCPKeys.tool_calls: native_tool_calls}
        if tool_calls:
            return {
                MCPKeys.tool_calls: [
                    {
                        MCPKeys.tool_id: tool_call.id,
                        MCPKeys.function: {
                            MCPKeys.name: tool_call.name,
                            MCPKeys.arguments: json.dumps(tool_call.arguments, ensure_ascii=True),
                        },
                    }
                    for tool_call in tool_calls
                ]
            }
        return {}

    def append_packet_history(
        self,
        llm_conversation: LLMConversationPacket,
        response_text: str | None,
        tool_calls: list[LLMToolCall],
        native_tool_calls: list[dict[str, Any]],
        was_partial: bool,
    ) -> None:
        """Persist the current MCP step directly on packet history.

        Args:
            llm_conversation (LLMConversationPacket): Conversation packet to update.
            response_text (str | None): Assistant response text for this step.
            tool_calls (list[LLMToolCall]): Parsed tool calls for this step.
            native_tool_calls (list[dict[str, Any]]): Raw native tool-call payloads.
            was_partial (bool): Whether this step resumes an in-progress tool turn.
        """
        if was_partial:
            for message in self.build_tool_messages(llm_conversation):
                packet_message = build_packet_message(
                    message[LLMChatKeys.role],
                    message[LLMChatKeys.content],
                    name=message.get(LLMChatKeys.name),
                    metadata={MCPKeys.tool_call_id: message.get(MCPKeys.tool_call_id)},
                )
                if packet_message is not None:
                    llm_conversation.messages.append(packet_message)
            llm_conversation.messages = [message for message in llm_conversation.messages if message is not None]
        else:
            user_message = self.build_user_message(llm_conversation)
            if user_message is not None:
                packet_message = build_packet_message(
                    user_message[LLMChatKeys.role],
                    user_message[LLMChatKeys.content],
                    name=user_message.get(LLMChatKeys.name),
                )
                if packet_message is not None:
                    llm_conversation.messages.append(packet_message)

        assistant_message = build_packet_message(
            LLMChatKeys.assistant_value,
            response_text or "",
            metadata=self._build_assistant_message_metadata(tool_calls, native_tool_calls),
        )
        if assistant_message is not None:
            llm_conversation.messages.append(assistant_message)

    def update_packet_from_response(self, llm_conversation: LLMConversationPacket, response: Any) -> None:
        """Update a packet from a llama-cpp MCP response.

        Args:
            llm_conversation (LLMConversationPacket): Conversation packet to update.
            response (Any): Raw llama-cpp response.
        """
        if not isinstance(response, dict):
            return
        response_typed = cast(CreateChatCompletionResponse, response)
        choice = self.extract_choice(response_typed)
        if choice is None:
            return

        was_partial = is_partial_llm_turn(llm_conversation)
        message = cast(dict[str, Any], choice.get(LLMChatKeys.message, {}))
        raw_content = message.get(LLMChatKeys.content)
        response_text = str(raw_content) if raw_content is not None else None

        native_tool_calls = cast(list[dict[str, Any]], message.get(MCPKeys.tool_calls, []))
        tool_calls = self._extract_native_tool_calls(message)
        if not tool_calls:
            tool_calls = self._extract_text_tool_calls(response_text)

        combined_response = combine_assistant_responses(llm_conversation.response, response_text)
        _, history_response_text = self.split_reasoning_response(response_text)
        cleaned_history_response = self.cleanup_response_text(history_response_text)
        self.append_packet_history(
            llm_conversation, cleaned_history_response, tool_calls, native_tool_calls, was_partial
        )

        llm_conversation.response = combined_response
        response_typed = cast(CreateChatCompletionResponse, llm_conversation.response)
        self.update_packet_metadata(llm_conversation, response_typed, is_partial=bool(tool_calls))

        if tool_calls:
            llm_conversation.tool_calls = tool_calls
            self._update_tool_failure_count(llm_conversation)
            llm_conversation.tool_results = []
            return

        self._cleanup_conversation_state(llm_conversation)

    def _get_tool_failure_count(self, llm_conversation: LLMConversationPacket) -> int:
        """Return the consecutive tool-failure count for one packet.

        Args:
            llm_conversation (LLMConversationPacket): Conversation packet to inspect.

        Returns:
            int: Consecutive failure count for the packet.
        """
        return self.tool_failure_counts.get(str(llm_conversation.id), 0)

    def _update_tool_failure_count(self, llm_conversation: LLMConversationPacket) -> None:
        """Update consecutive tool-failure count from the current tool results.

        Args:
            llm_conversation (LLMConversationPacket): Conversation packet being processed.
        """
        if any(result.is_error for result in llm_conversation.tool_results):
            self.tool_failure_counts[str(llm_conversation.id)] = self._get_tool_failure_count(llm_conversation) + 1
            return

        self.tool_failure_counts[str(llm_conversation.id)] = 0

    def _cleanup_conversation_state(self, llm_conversation: LLMConversationPacket) -> None:
        """Clear MCP state from a completed conversation packet.

        Args:
            llm_conversation (LLMConversationPacket): Conversation packet to clean up.
        """
        llm_conversation.tool_calls = []
        llm_conversation.tool_results = []
        self.tool_failure_counts.pop(str(llm_conversation.id), None)

    def _stop_packet_after_max_retries(self, llm_conversation: LLMConversationPacket) -> None:
        """Stop an MCP loop after too many consecutive tool failures.

        Args:
            llm_conversation (LLMConversationPacket): Conversation packet to stop.
        """
        self.logger.warning(
            f"Stopping MCP loop for packet {llm_conversation.id} after "
            f"{self._get_tool_failure_count(llm_conversation)} consecutive tool failures."
        )
        self._cleanup_conversation_state(llm_conversation)
        if llm_conversation.termination is None:
            llm_conversation.termination = self._build_termination_on_max_retries()
            return

        llm_conversation.termination.is_partial = False
        llm_conversation.termination.stop_reason = "max_tool_retries"

    @staticmethod
    def _build_termination_on_max_retries() -> LLMTermination:
        """Build termination metadata for a retry-stopped MCP packet.

        Returns:
            LLMTermination: Termination object for a stopped MCP loop.
        """
        return LLMTermination(stop_reason="max_tool_retries", is_partial=False)

    def execute(self, container: DataContainer) -> DataContainer:
        """Process all conversation packets with MCP support.

        Args:
            container (DataContainer): Input container.

        Returns:
            DataContainer: Updated container with llama-cpp MCP state.
        """
        self.has_pending_tool_calls = False
        if not container.llm_conversations:
            self.logger.debug("Container has no llm conversations to process. Returning.")
            return container

        for llm_conversation in container.llm_conversations:
            self.process_llm_packet(llm_conversation=llm_conversation, container=container)
            if (
                llm_conversation.tool_calls
                and self._get_tool_failure_count(llm_conversation) >= self.attributes.max_tool_retries
            ):
                self._stop_packet_after_max_retries(llm_conversation)
            self.has_pending_tool_calls = self.has_pending_tool_calls or bool(llm_conversation.tool_calls)

        return container

    def num_elements(self) -> int:
        """Determine whether the MCP loop should continue.

        Returns:
            int: `1` when pending tool calls exist, `-1` otherwise.
        """
        return 1 if self.has_pending_tool_calls else -1

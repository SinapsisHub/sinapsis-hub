from typing import Any

from pydantic import Field
from sinapsis.data_transport import (
    DataContainer,
    LLMConversationPacket,
    LLMPerformance,
    LLMProviderInfo,
    LLMTermination,
    LLMUsage,
)
from sinapsis.template import OutputTypes, UIPropertiesMetadata
from sinapsis_chatbots_base.helpers.env_vars import HF_TOKEN
from sinapsis_chatbots_base.helpers.tags import Tags
from sinapsis_chatbots_base.templates.llm_runtime_base import LLMRuntimeBase
from sinapsis_chatbots_base.templates.llm_template_base import LLMTemplateBaseAttributes
from vllm import LLM, AsyncLLMEngine, SamplingParams
from vllm.outputs import RequestOutput

from sinapsis_vllm.helpers.schemas import vLLMCompletionArgs, vLLMInitArgs


class vLLMTextCompletionAttributes(LLMTemplateBaseAttributes):
    """Attributes for vLLM text completion templates.

    Attributes:
        init_args (vLLMInitArgs): vLLM engine configuration arguments.
        completion_args (vLLMCompletionArgs): vLLM sampling and generation arguments.
    """

    init_args: vLLMInitArgs
    completion_args: vLLMCompletionArgs = Field(default_factory=vLLMCompletionArgs)


class vLLMTextCompletion(LLMRuntimeBase):
    """Template for configuring and running a vLLM-based text completion model.

    Usage example:
        agent:
          name: my_test_agent
        templates:
        - template_name: InputTemplate
          class_name: InputTemplate
          attributes: {}
        - template_name: vLLMTextCompletion
          class_name: vLLMTextCompletion
          template_input: InputTemplate
          attributes:
            init_args:
              llm_model_name: Qwen/Qwen3-1.7B
              max_model_len: 4096
              dtype: auto
            completion_args:
              temperature: 0.7
              top_p: 0.8
              max_tokens: 512
    """

    UIProperties = UIPropertiesMetadata(
        category="vLLM",
        output_type=OutputTypes.TEXT,
        tags=[Tags.CHATBOTS, Tags.CONTEXT, Tags.LLM, Tags.TEXT_COMPLETION, Tags.TEXT],
    )

    AttributesBaseModel = vLLMTextCompletionAttributes
    attributes: AttributesBaseModel

    def init_llm_model(self) -> LLM | AsyncLLMEngine:
        """Initialize the vLLM engine.

        Returns:
            LLM: Configured vLLM engine.
        """
        return LLM(
            model=self.attributes.init_args.llm_model_name,
            # Let Hugging Face resolve HF_TOKEN without logging its value.
            hf_token=True if HF_TOKEN else None,
            **self.attributes.init_args.model_dump(exclude={"llm_model_name"}),
        )

    def initialize(self) -> None:
        """Initialize the backend and sampling parameters."""
        super().initialize()
        completion_kwargs = self.attributes.completion_args.model_dump(exclude_none=True, exclude={"response_format"})
        structured_outputs = self.attributes.completion_args.response_format.to_vllm_format()
        if structured_outputs is not None:
            completion_kwargs["structured_outputs"] = structured_outputs
        self.sampling_params = SamplingParams(**completion_kwargs)

    def build_backend_payload(
        self, llm_conversation: LLMConversationPacket, container: DataContainer | None = None
    ) -> list[dict[str, Any]]:
        """Build the vLLM chat payload.

        Args:
            llm_conversation (LLMConversationPacket): Conversation packet to convert.
            container (DataContainer | None): Optional container holding shared context.

        Returns:
            list[dict[str, Any]]: Message list for `llm.chat()`.
        """
        return self.build_messages(llm_conversation, container=container)

    def invoke_backend(self, payload: Any, llm_conversation: LLMConversationPacket) -> list[RequestOutput]:
        """Execute the vLLM request.

        Args:
            payload (Any): vLLM message payload.
            llm_conversation (LLMConversationPacket): Conversation packet being processed.

        Returns:
            list[RequestOutput]: Raw vLLM response list.
        """
        _ = llm_conversation
        if self.llm is None:
            raise ValueError("LLM client has not been initialized.")

        return self.llm.chat(messages=payload, sampling_params=self.sampling_params, use_tqdm=False)

    @staticmethod
    def _build_performance(request_output: RequestOutput) -> LLMPerformance | None:
        """Build normalized performance metrics from a vLLM request output.

        Args:
            request_output (RequestOutput): vLLM request output.

        Returns:
            LLMPerformance | None: Performance metrics when available.
        """
        metrics = getattr(request_output, "metrics", None)
        if metrics is None:
            return None

        ttfb = getattr(metrics, "first_token_latency", None)
        scheduled_ts = getattr(metrics, "scheduled_ts", None)
        last_token_ts = getattr(metrics, "last_token_ts", None)
        decode_time = None
        if scheduled_ts and last_token_ts and last_token_ts >= scheduled_ts:
            decode_time = last_token_ts - scheduled_ts

        num_generation_tokens = getattr(metrics, "num_generation_tokens", None)
        tokens_per_second = None
        if decode_time and num_generation_tokens:
            tokens_per_second = num_generation_tokens / decode_time

        if ttfb is None and decode_time is None and tokens_per_second is None:
            return None

        return LLMPerformance(
            time_to_first_token=ttfb, latency_seconds=decode_time, tokens_per_second=tokens_per_second
        )

    def update_packet_from_request_output(
        self, llm_conversation: LLMConversationPacket, request_output: RequestOutput
    ) -> None:
        """Update a packet from a single vLLM request output.

        Args:
            llm_conversation (LLMConversationPacket): Conversation packet to update.
            request_output (RequestOutput): Single vLLM request output.
        """
        if not request_output.outputs:
            raise RuntimeError("vLLM returned a request without a completion")

        completion = request_output.outputs[0]
        prompt_tokens = len(request_output.prompt_token_ids) if request_output.prompt_token_ids is not None else None
        output_tokens = len(completion.token_ids) if completion.token_ids is not None else None
        total_tokens = None
        if prompt_tokens is not None or output_tokens is not None:
            total_tokens = (prompt_tokens or 0) + (output_tokens or 0)

        llm_conversation.response = completion.text or None
        llm_conversation.provider_info = LLMProviderInfo(
            provider="vllm", model_name=self.attributes.init_args.llm_model_name
        )
        llm_conversation.termination = LLMTermination(
            finish_reason=completion.finish_reason,
            stop_reason=str(completion.stop_reason) if completion.stop_reason is not None else None,
            is_partial=not request_output.finished,
        )
        llm_conversation.usage = LLMUsage(
            input_tokens=prompt_tokens, output_tokens=output_tokens, total_tokens=total_tokens
        )

        performance = self._build_performance(request_output)
        if performance is not None:
            llm_conversation.performance = performance

    def update_packet_from_response(self, llm_conversation: LLMConversationPacket, response: Any) -> None:
        """Update a packet from the vLLM response list.

        Args:
            llm_conversation (LLMConversationPacket): Conversation packet to update.
            response (Any): Raw vLLM response object.
        """
        if len(response) != 1:
            raise RuntimeError("Expected exactly one vLLM request output")
        self.update_packet_from_request_output(llm_conversation, response[0])

    def _shut_down(self) -> None:
        """Shut down the vLLM engine."""
        self.logger.info(f"Initiating shutdown for vLLM instance `{self.instance_name}`...")
        # vLLM 0.15 LLM owns its engine; there is no documented LLM.shutdown().
        # Release the owned reference, not global distributed/CUDA state.
        self.llm = None

    def reset_state(self, template_name: str | None = None) -> None:
        """Reinitialize only this engine, without global CUDA cleanup."""
        _ = template_name
        self._shut_down()
        self.initialize()

    def cancel_execution(self) -> None:
        """The blocking LLM.chat API has no per-request abort handle.

        Do not destroy a shared model during a request. Use the streaming Template
        when request-level cancellation is required.
        """
        self.logger.warning("Blocking vLLM cancellation is not supported; use the streaming Template")

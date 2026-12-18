import asyncio
import uuid
from contextlib import aclosing
from threading import Lock
from collections.abc import AsyncGenerator
from typing import Any

from sinapsis.data_transport import LLMConversationPacket, LLMProviderInfo, LLMTermination
from sinapsis.template import OutputTypes, UIPropertiesMetadata
from sinapsis_chatbots_base.helpers.env_vars import HF_TOKEN
from sinapsis_chatbots_base.helpers.tags import Tags
from sinapsis_chatbots_base.templates.llm_streaming_base import LLMStreamingTemplateBase
from typing_extensions import override
from vllm import AsyncLLMEngine
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.outputs import RequestOutput
from vllm.sampling_params import RequestOutputKind

from sinapsis_vllm.helpers.requests import aggregate_event, is_cache_hit
from sinapsis_vllm.templates.vllm_text_completion import vLLMTextCompletion


class vLLMStreamingTextCompletion(LLMStreamingTemplateBase, vLLMTextCompletion):
    """Streaming version of the vLLM text completion template.

    Usage example:
        agent:
          name: my_test_agent
        templates:
        - template_name: InputTemplate
          class_name: InputTemplate
          attributes: {}
        - template_name: vLLMStreamingTextCompletion
          class_name: vLLMStreamingTextCompletion
          template_input: InputTemplate
          attributes:
            init_args:
              llm_model_name: Qwen/Qwen3-1.7B
              max_model_len: 4096
            completion_args:
              temperature: 0.7
              max_tokens: 512
    """

    UIProperties = UIPropertiesMetadata(
        category="vLLM",
        output_type=OutputTypes.TEXT,
        tags=[Tags.CHATBOTS, Tags.CONTEXT, Tags.LLM, Tags.TEXT_COMPLETION, Tags.TEXT, Tags.STREAMING],
    )

    IS_STREAMING = True

    def init_llm_model(self) -> AsyncLLMEngine:
        """Initialize the vLLM async engine.

        Returns:
            AsyncLLMEngine: Initialized async engine.
        """
        engine_args = AsyncEngineArgs(
            model=self.attributes.init_args.llm_model_name,
            # Let Hugging Face resolve HF_TOKEN without logging its value.
            hf_token=True if HF_TOKEN else None,
            **self.attributes.init_args.model_dump(exclude={"llm_model_name"}),
        )
        return AsyncLLMEngine.from_engine_args(engine_args)

    def initialize(self) -> None:
        """Initialize the async engine and streaming sampling params."""
        self._active_requests = {}
        self._request_lock = Lock()
        super().initialize()
        self.sampling_params.output_kind = RequestOutputKind.DELTA

    @override
    def invoke_backend(self, payload: Any, llm_conversation: LLMConversationPacket) -> Any:
        """Streaming templates use `async_execute` instead of the sync backend path.

        Args:
            payload (Any): Unused synchronous payload.
            llm_conversation (LLMConversationPacket): Unused conversation packet.

        Returns:
            Any: This method does not return a value.

        Raises:
            NotImplementedError: Always raised for the sync path.
        """
        _ = payload
        _ = llm_conversation
        raise NotImplementedError("Use `async_execute` for vLLMStreamingTextCompletion.")

    async def stream_backend(
        self, payload: Any, llm_conversation: LLMConversationPacket
    ) -> AsyncGenerator[RequestOutput, None]:
        """Yield raw request outputs from the async vLLM engine.

        Args:
            payload (Any): Chat messages to stream.
            llm_conversation (LLMConversationPacket): Conversation packet being processed.

        Yields:
            RequestOutput: Delta request outputs from vLLM.
        """
        if is_cache_hit(llm_conversation):
            return
        if self.llm is None:
            raise ValueError("LLM client has not been initialized.")
        input_message = payload
        tokenizer = self.llm.get_tokenizer()
        prompt = tokenizer.apply_chat_template(input_message, tokenize=False, add_generation_prompt=True)
        request_id = str(uuid.uuid4())

        engine = self.llm
        loop = asyncio.get_running_loop()
        with self._request_lock:
            self._active_requests[request_id] = (loop, engine)
        finished = False
        try:
            async with aclosing(engine.generate(prompt, self.sampling_params, request_id)) as events:
                async for output in events:
                    finished = output.finished
                    yield output
        finally:
            with self._request_lock:
                self._active_requests.pop(request_id, None)
            if not finished:
                await engine.abort(request_id)

    @override
    def aggregate_stream_event(self, aggregated_event: RequestOutput | None, event: RequestOutput) -> RequestOutput:
        """Merge one vLLM stream event into the aggregated request output.

        Args:
            aggregated_event (RequestOutput | None): Aggregated request output so far.
            event (RequestOutput): Current vLLM stream event.

        Returns:
            RequestOutput: Aggregated request output.
        """
        return aggregate_event(aggregated_event, event)

    @override
    def extract_stream_delta(self, event: RequestOutput) -> str | None:
        """Extract the text delta from a vLLM stream event.

        Args:
            event (RequestOutput): Current vLLM stream event.

        Returns:
            str | None: Text delta, if available.
        """
        if not event.outputs:
            return None

        delta_text = event.outputs[0].text
        return delta_text or None

    def update_partial_packet_from_stream(
        self, partial_packet: LLMConversationPacket, event: RequestOutput, delta_text: str
    ) -> None:
        """Update a partial packet from one vLLM stream event.

        Args:
            partial_packet (LLMConversationPacket): Packet clone to mutate.
            event (RequestOutput): Current vLLM stream event.
            delta_text (str): Text delta extracted from the event.
        """
        partial_packet.response = delta_text
        partial_packet.provider_info = LLMProviderInfo(
            provider="vllm", model_name=self.attributes.init_args.llm_model_name
        )
        partial_packet.termination = LLMTermination(is_partial=not event.finished)

    def finalize_stream_packet(self, llm_conversation: LLMConversationPacket, aggregated_event: RequestOutput) -> None:
        """Finalize one packet from the aggregated vLLM stream output.

        Args:
            llm_conversation (LLMConversationPacket): Conversation packet to update.
            aggregated_event (RequestOutput): Aggregated vLLM request output.
        """
        self.update_packet_from_request_output(llm_conversation, aggregated_event)

    def _shut_down(self) -> None:
        """Shut down the vLLM async engine."""
        self.logger.info(f"Initiating shutdown for vLLM instance `{self.instance_name}`...")
        if self.llm is not None:
            engine, self.llm = self.llm, None
            engine.shutdown()

    def cancel_execution(self) -> None:
        """Schedule request-level abort on each request's owning loop; keep the engine."""
        with self._request_lock:
            requests = list(self._active_requests.items())
        for request_id, (loop, engine) in requests:
            if loop.is_running():
                future = asyncio.run_coroutine_threadsafe(engine.abort(request_id), loop)
                future.add_done_callback(self._log_abort_failure)

    def _log_abort_failure(self, future: Any) -> None:
        if not future.cancelled() and (error := future.exception()) is not None:
            self.logger.warning("vLLM request abort failed: %s", error)

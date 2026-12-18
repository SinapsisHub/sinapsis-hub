"""Local OpenVINO GenAI chat generation over canonical conversation packets."""

from collections.abc import Generator
from queue import Queue
from threading import Event, Thread
from typing import Any, ClassVar, Literal

from sinapsis.template import OutputTypes, UIPropertiesMetadata
from sinapsis_chatbots_base.helpers.schemas import LLMInitArgs

from sinapsis_inference_base.text import LocalTextAttributes, LocalTextGeneration, LocalTextStream, TextResult, model_directory


class OpenVINOInitArgs(LLMInitArgs):
    """Native target device; no implicit changes to the configured device."""

    device: Literal["CPU", "GPU", "NPU"] = "CPU"


class OpenVINOTextAttributes(LocalTextAttributes):
    """Local model directory and OpenVINO GenAI configuration."""

    init_args: OpenVINOInitArgs


class OpenVINOGenAITextGeneration(LocalTextGeneration):
    """Run preconverted GenAI model and tokenizer using the native LLMPipeline."""

    AttributesBaseModel = OpenVINOTextAttributes
    attributes: OpenVINOTextAttributes
    provider: ClassVar[str] = "openvino_genai"
    UIProperties = UIPropertiesMetadata(category="Chatbots", output_type=OutputTypes.TEXT, tags=["LLM", "OpenVINO"])

    def init_llm_model(self) -> Any:
        """Load the IR and tokenizer once; never load an unconverted HF checkpoint."""
        import openvino_genai as ovg

        path = model_directory(self.attributes.init_args.llm_model_name, "openvino_model.xml")
        if not (path / "openvino_tokenizer.xml").is_file() or not (path / "openvino_detokenizer.xml").is_file():
            raise ValueError("GenAI model requires exported tokenizer and detokenizer IR files")
        return ovg.LLMPipeline(str(path), self.attributes.init_args.device)

    def _request(self, messages: list[dict[str, Any]], streamer: Any = None) -> TextResult:
        import openvino_genai as ovg

        if self.llm is None:
            raise RuntimeError("OpenVINO model is closed")
        history = ovg.ChatHistory()
        for message in messages:
            history.append(message)
        args = self.attributes.completion_args
        config = self.llm.get_generation_config()
        config.max_new_tokens = args.max_tokens
        config.num_beams = 1
        config.num_return_sequences = 1
        config.do_sample = bool(args.temperature)
        if args.temperature:
            config.temperature = args.temperature
            if args.top_p is not None:
                config.top_p = args.top_p
            if args.top_k:
                config.top_k = args.top_k
        result = self.llm.generate(history, config, streamer)
        text = result if isinstance(result, str) else result.texts[0]
        metrics = getattr(result, "perf_metrics", None)
        inputs = int(metrics.get_num_input_tokens()) if metrics is not None else None
        outputs = int(metrics.get_num_generated_tokens()) if metrics is not None else None
        return TextResult(text, inputs, outputs)

    def generate(self, messages: list[dict[str, Any]]) -> TextResult:
        """Generate with an independent packet-provided chat history."""
        return self._request(messages)


class OpenVINOGenAIStreamingTextGeneration(LocalTextStream, OpenVINOGenAITextGeneration):
    """Bridge the SDK's blocking callback into real incremental container updates."""

    UIProperties = UIPropertiesMetadata(category="Chatbots", output_type=OutputTypes.TEXT,
                                        tags=["LLM", "OpenVINO", "Streaming"])

    def events(self, messages: list[dict[str, Any]]) -> Generator[TextResult, None, None]:
        """Own one cancellable and joined worker for the SDK callback API.

        The native generation count bounds the number of queue events. We do not
        create a daemon, background scheduler, or reuse the request chat state.
        """
        import openvino_genai as ovg

        queue: Queue[TextResult | BaseException | None] = Queue()
        stopped = Event()

        def streamer(text: str) -> Any:
            if stopped.is_set():
                return ovg.StreamingStatus.STOP
            if text:
                queue.put(TextResult(text))
            return ovg.StreamingStatus.RUNNING

        def generate() -> None:
            try:
                final = self._request(messages, streamer)
                queue.put(TextResult("", final.input_tokens, final.output_tokens))
            except BaseException as exc:
                queue.put(exc)
            finally:
                queue.put(None)

        worker = Thread(target=generate, name="sinapsis-openvino-stream")
        worker.start()
        try:
            while (event := queue.get()) is not None:
                if isinstance(event, BaseException):
                    raise event
                yield event
        finally:
            stopped.set()
            worker.join()

"""Shared result handling for local text backends; imported only by LLM extras."""

from abc import abstractmethod
from collections.abc import AsyncGenerator, Generator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, ClassVar

from pydantic import Field, model_validator
from sinapsis.data_transport import DataContainer, LLMConversationPacket, LLMProviderInfo, LLMTermination, LLMUsage
from sinapsis_chatbots_base.helpers.performance import build_client_side_performance
from sinapsis_chatbots_base.helpers.schemas import LLMCompletionArgs, LLMInitArgs
from sinapsis_chatbots_base.templates.llm_streaming_base import LLMStreamingTemplateBase
from sinapsis_chatbots_base.templates.llm_template_base import LLMTemplateBase, LLMTemplateBaseAttributes


class LocalTextArgs(LLMCompletionArgs):
    """Text-only sampling settings shared by native generation adapters."""

    max_tokens: int = Field(default=128, ge=1)
    temperature: float | None = Field(default=0.0, ge=0)
    top_p: float | None = Field(default=None, gt=0, le=1)
    top_k: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def only_text(self) -> "LocalTextArgs":
        """Reject unsupported structured outputs rather than silently ignoring them."""
        if self.response_format.is_structured():
            raise ValueError("This local text backend does not support structured responses")
        return self


class LocalTextAttributes(LLMTemplateBaseAttributes):
    """Standard local model directory and completion options."""

    init_args: LLMInitArgs
    completion_args: LocalTextArgs = Field(default_factory=LocalTextArgs)


@dataclass(frozen=True)
class TextResult:
    """A text result or stream delta with optional actual token counts."""

    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None


def model_directory(name: str, pattern: str) -> Path:
    """Require an already-converted local artifact; never trigger export/download."""
    path = Path(name).expanduser().resolve(strict=True)
    if not path.is_dir() or not any(p.is_file() for p in path.glob(pattern)):
        raise ValueError(f"Model directory must contain {pattern}: {path}")
    return path


class LocalTextGeneration(LLMTemplateBase):
    """Use the existing conversation contract for a persistent local model."""

    AttributesBaseModel = LocalTextAttributes
    attributes: LocalTextAttributes
    provider: ClassVar[str]

    def build_backend_payload(
        self, llm_conversation: LLMConversationPacket, container: DataContainer | None = None
    ) -> list[dict[str, Any]]:
        """Render all packet-provided history and context; retain no backend chat state."""
        messages = self.build_messages(llm_conversation, container=container)
        if not messages or any(m.get("role") not in {"system", "user", "assistant"} or
                               not isinstance(m.get("content"), str) for m in messages):
            raise ValueError("This backend accepts text-only system/user/assistant messages")
        return messages

    @abstractmethod
    def generate(self, messages: list[dict[str, Any]]) -> TextResult:
        """Generate from canonical messages using the already-loaded backend."""

    def invoke_backend(self, payload: Any, llm_conversation: LLMConversationPacket) -> TextResult:
        """Measure the complete local request; never count guessed tokens."""
        start = perf_counter()
        result = self.generate(payload)
        llm_conversation.performance = build_client_side_performance(
            llm_conversation.performance, latency_seconds=perf_counter() - start, output_tokens=result.output_tokens
        )
        return result

    def update_packet_from_response(self, llm_conversation: LLMConversationPacket, response: Any) -> None:
        """Publish the response on the existing conversation packet."""
        if not isinstance(response, TextResult) or not response.text.strip():
            raise ValueError("Local generation returned no text")
        llm_conversation.response = response.text
        llm_conversation.provider_info = LLMProviderInfo(
            provider=self.provider, model_name=self.attributes.init_args.llm_model_name
        )
        llm_conversation.termination = LLMTermination(is_partial=False)
        llm_conversation.usage = LLMUsage(
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            total_tokens=(response.input_tokens + response.output_tokens)
            if response.input_tokens is not None and response.output_tokens is not None else None,
        )

    def _shut_down(self) -> None:
        self.llm = None

    def reset_state(self, template_name: str | None = None) -> None:
        """Reinitialize only on an explicit reset, not between calls."""
        _ = template_name
        self._shut_down()
        self.initialize()


class LocalTextStream(LLMStreamingTemplateBase):
    """Adapt real incremental backend chunks to the existing streaming lifecycle."""

    @abstractmethod
    def events(self, messages: list[dict[str, Any]]) -> Generator[TextResult, None, None]:
        """Yield genuine text deltas and final token-count metadata."""

    def generate(self, messages: list[dict[str, Any]]) -> TextResult:
        """Collect the same native generation path for non-streaming requests."""
        result = None
        for event in self.events(messages):
            result = self.aggregate_stream_event(result, event)
        return result or TextResult("")

    async def stream_backend(
        self, payload: Any, llm_conversation: LLMConversationPacket
    ) -> AsyncGenerator[TextResult, None]:
        """Emit as the native backend produces chunks; close on cancellation."""
        start = perf_counter()
        output_tokens = None
        with closing(self.events(payload)) as events:
            for event in events:
                if event.output_tokens is not None:
                    output_tokens = event.output_tokens
                yield event
        llm_conversation.performance = build_client_side_performance(
            llm_conversation.performance, latency_seconds=perf_counter() - start, output_tokens=output_tokens
        )

    def aggregate_stream_event(self, aggregated_event: TextResult | None, event: TextResult) -> TextResult:
        """Accumulate deltas; update counts only when measured by the backend."""
        previous = aggregated_event or TextResult("")
        return TextResult(
            previous.text + event.text,
            event.input_tokens if event.input_tokens is not None else previous.input_tokens,
            event.output_tokens if event.output_tokens is not None else previous.output_tokens,
        )

    def extract_stream_delta(self, event: TextResult) -> str | None:
        """Extract a genuine incremental string, ignoring metadata-only events."""
        return event.text or None

    def update_partial_packet_from_stream(
        self, partial_packet: LLMConversationPacket, event: TextResult, delta_text: str
    ) -> None:
        """Use canonical partial response semantics."""
        _ = event
        partial_packet.response = delta_text
        partial_packet.provider_info = LLMProviderInfo(
            provider=self.provider, model_name=self.attributes.init_args.llm_model_name
        )
        partial_packet.termination = LLMTermination(is_partial=True)

    def finalize_stream_packet(self, llm_conversation: LLMConversationPacket, aggregated_event: TextResult) -> None:
        """Publish the complete text and usage on the original packet."""
        self.update_packet_from_response(llm_conversation, aggregated_event)

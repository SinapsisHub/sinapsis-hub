"""Text generation with a previously exported Optimum ExecuTorch model."""

from typing import Any, ClassVar

from pydantic import Field, model_validator
from sinapsis.template import OutputTypes, UIPropertiesMetadata
from sinapsis_chatbots_base.helpers.schemas import LLMInitArgs

from sinapsis_inference_base.text import LocalTextArgs, LocalTextAttributes, LocalTextGeneration, TextResult, model_directory


class ExecuTorchLLMInitArgs(LLMInitArgs):
    """Context limit of the exported runner."""

    max_context_tokens: int = Field(default=512, ge=2)


class ExecuTorchLLMCompletionArgs(LocalTextArgs):
    """The upstream Python text runner determines sampling from its export."""

    @model_validator(mode="after")
    def reject_sampling_overrides(self) -> "ExecuTorchLLMCompletionArgs":
        """Avoid promising sampling options not exposed by the runner."""
        if self.temperature not in (None, 0.0) or self.top_p is not None or self.top_k is not None:
            raise ValueError("ExecuTorch text runner uses its native sampling settings")
        return self


class ExecuTorchLLMAttributes(LocalTextAttributes):
    """Configuration for the exported text-generation model."""

    init_args: ExecuTorchLLMInitArgs
    completion_args: ExecuTorchLLMCompletionArgs = Field(default_factory=ExecuTorchLLMCompletionArgs)


class ExecuTorchTextGeneration(LocalTextGeneration):
    """Run the upstream exported-LLM Python adapter, not torch graph inference."""

    AttributesBaseModel = ExecuTorchLLMAttributes
    attributes: ExecuTorchLLMAttributes
    provider: ClassVar[str] = "executorch"
    UIProperties = UIPropertiesMetadata(category="Chatbots", output_type=OutputTypes.TEXT, tags=["LLM", "ExecuTorch"])

    def init_llm_model(self) -> Any:
        """Require one local PTE plus its tokenizer, preventing implicit export."""
        from optimum.executorch import ExecuTorchModelForCausalLM
        from transformers import AutoTokenizer

        path = model_directory(self.attributes.init_args.llm_model_name, "*.pte")
        tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
        model = ExecuTorchModelForCausalLM.from_pretrained(str(path))
        return model, tokenizer

    def generate(self, messages: list[dict[str, Any]]) -> TextResult:
        """Format the canonical history and respect the exported context limit."""
        if self.llm is None:
            raise RuntimeError("ExecuTorch model is closed")
        model, tokenizer = self.llm
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
        limit = prompt_tokens + self.attributes.completion_args.max_tokens
        if limit > self.attributes.init_args.max_context_tokens:
            raise ValueError("Prompt plus generation exceeds the configured exported context")
        result = model.text_generation(tokenizer=tokenizer, prompt=prompt, max_seq_len=limit)
        if isinstance(result, list) and len(result) == 1:
            result = result[0]
        if not isinstance(result, str):
            raise TypeError("Unexpected ExecuTorch generation result")
        # Some versions return the prompt alongside generated text. Strip only
        # the exact prefix; do not guess token usage from re-tokenized output.
        return TextResult(result.removeprefix(prompt))

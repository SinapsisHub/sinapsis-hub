import json
from typing import Any, Literal

from llama_cpp import LLAMA_DEFAULT_SEED
from llama_cpp.llama_grammar import LlamaGrammar
from pydantic import Field
from sinapsis_chatbots_base.helpers.schemas import LLMCompletionArgs, LLMInitArgs, LLMResponseFormat


class LLaMACPPInitArgs(LLMInitArgs):
    """LLaMA-specific arguments for initializing the `llama_cpp.Llama` model.

    Attributes:
        llm_model_name (str): Model repo/name or local identifier to load from.
        llm_model_file (str): GGUF filename to load.
        n_gpu_layers (int): Layers to offload to GPU (0=CPU, -1=all). Defaults to `0`.
        split_mode (Literal[0,1,2]): Multi-GPU split mode (0=none, 1=row, 2=layer). Defaults to `0`.
        main_gpu (int): Primary GPU index. Defaults to `0`.
        tensor_split (list[float] | None): Per-GPU split fractions. Defaults to `None`.
        use_mmap (bool): Whether to memory-map the model file. Defaults to `True`.
        use_mlock (bool): Whether to lock the model in RAM. Defaults to `False`.
        seed (int): Base RNG seed. Defaults to `LLAMA_DEFAULT_SEED`.
        n_ctx (int): Context window size. Defaults to `512`.
        n_batch (int): Prompt/prefill batch size. Defaults to `2048`.
        n_ubatch (int): Micro-batch size. Defaults to `512`.
        n_threads (int | None): CPU threads for generation. Defaults to `None`.
        n_threads_batch (int | None): CPU threads for prompt eval. Defaults to `None`.
        flash_attn_type (Literal[-1,0,1]): Flash-attention policy. Defaults to `-1`.
        offload_kqv (bool): Whether to offload KV/attention tensors to GPU. Defaults to `False`.
        lora_path (str | None): LoRA adapter path. Defaults to `None`.
        lora_scale (float): LoRA strength. Defaults to `1.0`.
        lora_base (str | None): Optional base model path for LoRA setups. Defaults to `None`.
        chat_format (str | None): Chat template id used by `create_chat_completion`. Defaults to `None`.
        verbose (bool): Verbose llama.cpp logging. Defaults to `True`.
    """

    llm_model_file: str
    n_gpu_layers: int = 0
    split_mode: Literal[0, 1, 2] = 0
    main_gpu: int = 0
    tensor_split: list[float] | None = None
    use_mmap: bool = True
    use_mlock: bool = False
    seed: int = LLAMA_DEFAULT_SEED
    n_ctx: int = 512
    n_batch: int = 2048
    n_ubatch: int = 512
    n_threads: int | None = None
    n_threads_batch: int | None = None
    flash_attn_type: Literal[-1, 0, 1] = -1
    offload_kqv: bool = False
    lora_base: str | None = None
    lora_scale: float = 1.0
    lora_path: str | None = None
    chat_format: str | None = None
    verbose: bool = True
    last_n_tokens_size: int = 64


class LLaMACPPResponseFormat(LLMResponseFormat):
    """LLaMACPP-specific structured-output configuration."""

    def to_llama_format(self) -> dict[str, Any]:
        """Convert the provider-neutral response format into llama-cpp format.

        Returns:
            dict[str, Any]: `create_chat_completion()` compatible response format.
        """
        result: dict[str, Any] = {"type": self.type_}
        if self.is_structured() and self.has_schema():
            result["schema"] = self.to_json_schema()
        return result

    def to_grammar(self) -> LlamaGrammar | None:
        """Convert the response format into a llama grammar when structured output is requested.

        Returns:
            LlamaGrammar | None: Grammar constraining the output to valid JSON.
        """
        if not self.is_structured():
            return None

        schema = self.to_json_schema() or {"type": "object"}
        return LlamaGrammar.from_json_schema(json.dumps(schema))


class LLaMACPPCompletionArgs(LLMCompletionArgs):
    """LLaMA-specific arguments for `create_chat_completion`.

    Attributes:
        max_tokens (int): Maximum number of output tokens.
        min_p (float): Minimum probability threshold. Defaults to `0.05`.
        typical_p (float): Typical sampling value. Defaults to `1.0`.
        stop (str | list[str] | None): Stop sequence(s). Defaults to `None`.
        frequency_penalty (float): Frequency penalty. Defaults to `0.0`.
        presence_penalty (float): Presence penalty. Defaults to `0.0`.
        repeat_penalty (float): Repetition penalty. Defaults to `1.0`.
        seed (int | None): Per-request seed override. Defaults to `None`.
        logit_bias (dict[int, float] | None): Token logit bias overrides. Defaults to `None`.
        response_format (LLaMACPPResponseFormat): LLaMA structured-output configuration.
    """

    max_tokens: int
    min_p: float = 0.05
    typical_p: float = 1.0
    stop: str | list[str] | None = None
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    repeat_penalty: float = 1.0
    # penalty_last_n: int = 64
    seed: int | None = None
    logit_bias: dict[int, float] | None = None
    response_format: LLaMACPPResponseFormat = Field(default_factory=LLaMACPPResponseFormat)

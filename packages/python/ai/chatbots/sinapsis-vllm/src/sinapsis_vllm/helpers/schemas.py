from pydantic import Field, model_validator
from sinapsis.env_vars import SINAPSIS_CACHE_DIR
from sinapsis_chatbots_base.helpers.schemas import LLMCompletionArgs, LLMInitArgs, LLMResponseFormat
from vllm.entrypoints.llm import ModelDType, QuantizationMethods, TokenizerMode
from vllm.sampling_params import StructuredOutputsParams


class vLLMInitArgs(LLMInitArgs):
    """Configuration arguments for initializing a vLLM engine.

    Attributes:
        tokenizer_mode (TokenizerMode): Tokenizer mode.
        trust_remote_code (bool): Whether to allow custom model code.
        download_dir (str): Directory where weights are downloaded and loaded from.
        tensor_parallel_size (int): Number of GPUs used for tensor parallelism.
        dtype (ModelDType): Weight and activation dtype.
        quantization (QuantizationMethods | None): Quantization method, when used.
        seed (int): Random seed used by the engine.
        gpu_memory_utilization (float): Fraction of GPU memory reserved for the model.
        max_num_seqs (int): Maximum concurrent sequences.
        max_model_len (int | None): Maximum model context length.
        cpu_offload_gb (float): CPU offload size in GB.
        enforce_eager (bool): Whether to disable CUDA graphs and force eager execution.
        disable_log_stats (bool): Whether to disable periodic runtime stats logging.
    """

    tokenizer_mode: TokenizerMode = "auto"
    trust_remote_code: bool = False
    download_dir: str = SINAPSIS_CACHE_DIR
    tensor_parallel_size: int = Field(default=1, ge=1)
    dtype: ModelDType = "auto"
    quantization: QuantizationMethods | None = None
    seed: int = 0
    gpu_memory_utilization: float = Field(default=0.9, gt=0, le=1)
    max_num_seqs: int = Field(default=256, ge=1)
    max_model_len: int | None = Field(default=None, ge=1)
    cpu_offload_gb: float = Field(default=0, ge=0)
    enforce_eager: bool = False
    disable_log_stats: bool = False


class vLLMMultimodalInitArgs(vLLMInitArgs):
    """Configuration arguments for vLLM multimodal models.

    Attributes:
        trust_remote_code (bool): Whether to allow custom model code.
        limit_mm_per_prompt (dict[str, int]): Per-prompt multimodal item limits.
    """

    trust_remote_code: bool = False
    limit_mm_per_prompt: dict[str, int] = Field(default_factory=lambda: {"image": 1})


class vLLMResponseFormat(LLMResponseFormat):
    """Structured output configuration for vLLM."""

    def to_vllm_format(self) -> StructuredOutputsParams | None:
        """Convert the response format into vLLM structured output params.

        Returns:
            StructuredOutputsParams | None: vLLM structured output parameters when needed.
        """
        if not self.is_structured():
            return None
        if self.has_schema():
            return StructuredOutputsParams(json=self.to_json_schema())
        return StructuredOutputsParams(json_object=True)


class vLLMCompletionArgs(LLMCompletionArgs):
    """Arguments for vLLM completion sampling.

    Attributes:
        presence_penalty (float): Penalty for introducing new tokens.
        frequency_penalty (float): Penalty based on token frequency.
        repetition_penalty (float): Penalty based on token repetition.
        min_p (float): Minimum relative token probability.
        seed (int | None): Optional per-request seed.
        stop (str | list[str] | None): Stop sequences.
        ignore_eos (bool): Whether EOS should be ignored.
        max_tokens (int): Maximum number of generated tokens.
        min_tokens (int): Minimum number of generated tokens.
        bad_words (list[str] | None): Words disallowed during generation.
        response_format (vLLMResponseFormat): Structured output configuration.
    """

    presence_penalty: float = Field(default=0.0, ge=-2, le=2)
    frequency_penalty: float = Field(default=0.0, ge=-2, le=2)
    repetition_penalty: float = Field(default=1.0, gt=0)
    min_p: float = Field(default=0.0, ge=0, le=1)
    seed: int | None = None
    stop: str | list[str] | None = None
    ignore_eos: bool = False
    max_tokens: int = Field(default=16, ge=1)
    min_tokens: int = Field(default=0, ge=0)
    bad_words: list[str] | None = None
    response_format: vLLMResponseFormat = Field(default_factory=vLLMResponseFormat)

    @model_validator(mode="after")
    def validate_token_limits(self) -> "vLLMCompletionArgs":
        """Reject incompatible token limits before model loading."""
        if self.min_tokens > self.max_tokens:
            raise ValueError("min_tokens must not exceed max_tokens")
        return self

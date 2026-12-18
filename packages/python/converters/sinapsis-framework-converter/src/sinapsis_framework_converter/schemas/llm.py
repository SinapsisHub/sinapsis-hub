"""Typed llm conversion arguments."""
from pathlib import Path
from typing import Literal
from pydantic import Field

from sinapsis_framework_converter.schemas.base import BackendOptions


class HuggingFaceModelQuantizerArgs(BackendOptions):
    """Compress a local Hugging Face checkpoint with LLM Compressor.

    Attributes:
        recipe_path (Path): Native LLM Compressor YAML recipe.
        calibration_dataset (Path | None): Optional local JSONL calibration dataset with a text column.
        num_calibration_samples (int): Maximum calibration samples.
        max_seq_length (int): Maximum token sequence length.
    """

    recipe_path: Path
    calibration_dataset: Path | None = None
    num_calibration_samples: int = Field(default=128, gt=0)
    max_seq_length: int = Field(default=2048, gt=0)


class HuggingFaceGGUFConverterArgs(BackendOptions):
    """Export a local Hugging Face checkpoint to GGUF using a pinned llama.cpp script.

    Attributes:
        conversion_script (Path): Path to the provisioned llama.cpp convert_hf_to_gguf.py.
        output_type (Literal["f32", "f16", "bf16", "q8_0"]): Output tensor representation.
    """

    conversion_script: Path
    output_type: Literal["f32", "f16", "bf16", "q8_0"] = "f16"


class GGUFModelQuantizerArgs(BackendOptions):
    """Quantize an existing GGUF model using llama-quantize.

    Attributes:
        quantize_executable (Path): Path to the provisioned llama-quantize executable.
        quantization_method (Literal["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "Q4_0", "Q5_0"]): GGUF quantization type.
        threads (int): Number of quantization threads.
    """

    quantize_executable: Path
    quantization_method: Literal["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "Q4_0", "Q5_0"] = "Q4_K_M"
    threads: int = Field(default=4, gt=0)


class HuggingFaceModelOptimizerArgs(BackendOptions):
    """Quantize and export a unified Hugging Face checkpoint with NVIDIA Model Optimizer.

    Attributes:
        calibration_dataset (Path): Local JSONL text calibration dataset.
        quantization_scheme (Literal["FP8_DEFAULT_CFG", "NVFP4_DEFAULT_CFG", "INT8_DEFAULT_CFG"]): ModelOpt preset.
        num_calibration_samples (int): Number of calibration texts.
        max_seq_length (int): Maximum calibration token length.
    """

    calibration_dataset: Path
    quantization_scheme: Literal["FP8_DEFAULT_CFG", "NVFP4_DEFAULT_CFG", "INT8_DEFAULT_CFG"] = "FP8_DEFAULT_CFG"
    num_calibration_samples: int = Field(default=32, gt=0)
    max_seq_length: int = Field(default=512, gt=0)


class HuggingFaceModelMergerArgs(BackendOptions):
    """Merge a local PEFT adapter into a local causal language model.

    Attributes:
        adapter_path (Path): Local PEFT adapter directory.
    """

    adapter_path: Path


class HuggingFaceMLXConverterArgs(BackendOptions):
    """Convert a local Hugging Face language model to MLX format.

    Attributes:
        quantize (bool): Whether to quantize the MLX checkpoint.
        q_bits (Literal[4, 8]): Quantization bits.
        q_group_size (Literal[32, 64, 128]): Quantization group size.
    """

    quantize: bool = True
    q_bits: Literal[4, 8] = 4
    q_group_size: Literal[32, 64, 128] = 64


class MLXModelQuantizerArgs(BackendOptions):
    """Quantize a local full-precision MLX checkpoint.

    Attributes:
        q_bits (Literal[4, 8]): Quantization bits.
        q_group_size (Literal[32, 64, 128]): Quantization group size.
    """

    q_bits: Literal[4, 8] = 4
    q_group_size: Literal[32, 64, 128] = 64


class HuggingFaceExecuTorchConverterArgs(BackendOptions):
    """Export a supported local language model using Optimum ExecuTorch.

    Attributes:
        recipe (Literal["xnnpack"]): Supported mobile CPU export recipe.
    """

    recipe: Literal["xnnpack"] = "xnnpack"


class HuggingFaceLiteRTConverterArgs(BackendOptions):
    """Export a supported local language model into a LiteRT-LM bundle directory.

    Attributes:
        litert_executable (Path | None): Explicit CLI from a separate SDK environment.
            If omitted, use litert-torch in the active interpreter environment.
    """

    litert_executable: Path | None = None


class HuggingFaceONNXConverterArgs(BackendOptions):
    """Export a supported Hugging Face model to ONNX graphs and companion files.

    Attributes:
        task (Literal["text-generation", "text-generation-with-past", "feature-extraction"]): Optimum export task.
    """

    task: Literal["text-generation", "text-generation-with-past", "feature-extraction"] = "text-generation-with-past"


class HuggingFaceORTGenAIConverterArgs(BackendOptions):
    """Build an ONNX Runtime GenAI model directory from a supported local checkpoint.

    Attributes:
        precision (Literal["int4", "fp32"]): CPU model builder precision.
    """

    precision: Literal["int4", "fp32"] = "int4"


class HuggingFaceOpenVINOConverterArgs(BackendOptions):
    """Export a supported causal language model to OpenVINO with optional weight compression.

    Attributes:
        weight_format (Literal["fp16", "fp32", "int8", "int4"]): OpenVINO output weight format.
    """

    weight_format: Literal["fp16", "fp32", "int8", "int4"] = "int4"


class HuggingFaceBitsAndBytesQuantizerArgs(BackendOptions):
    """Quantize a local causal language model to a Transformers bitsandbytes checkpoint.

    Attributes:
        bits (Literal[4, 8]): Weight quantization bit width.
        double_quant (bool): Enable nested quantization for 4-bit weights.
    """

    bits: Literal[4, 8] = 4
    double_quant: bool = True


class HuggingFaceQuarkQuantizerArgs(BackendOptions):
    """Quantize Hugging Face Safetensors directly with AMD Quark file-to-file quantization.

    Attributes:
        scheme (Literal["mxfp4", "fp8", "int4_wo_128"]): Supported file-to-file quantization scheme.
        device (str): Quark tensor processing device; select supported accelerator when available.
        exclude_layers (list[str]): Layer patterns excluded from quantization.
    """

    scheme: Literal["mxfp4", "fp8", "int4_wo_128"] = "mxfp4"
    device: str = "cpu"
    exclude_layers: list[str] = Field(default_factory=lambda: ["*lm_head"])


class HuggingFaceGGUFMultimodalConverterArgs(BackendOptions):
    """Export a supported multimodal checkpoint as a language GGUF plus a companion projector GGUF.

    Attributes:
        conversion_script (Path): Pinned llama.cpp converter script.
        output_type (Literal["f16", "bf16", "q8_0"]): Language model tensor representation.
    """

    conversion_script: Path
    output_type: Literal["f16", "bf16", "q8_0"] = "f16"

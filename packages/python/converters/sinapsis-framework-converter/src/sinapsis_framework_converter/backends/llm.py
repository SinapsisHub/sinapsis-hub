"""Independent LLM export backends for local checkpoints."""
import json
import sys
from pathlib import Path

from sinapsis_framework_converter.helpers.checkpoint import check_checkpoint as _checkpoint, check_saved_checkpoint as _saved_checkpoint
from sinapsis_framework_converter.helpers.tools import executable, require_files, run_tool
from sinapsis_framework_converter.schemas import (
    HuggingFaceGGUFConverterArgs, GGUFModelQuantizerArgs, HuggingFaceMLXConverterArgs,
    MLXModelQuantizerArgs, HuggingFaceExecuTorchConverterArgs, HuggingFaceLiteRTConverterArgs,
    HuggingFaceONNXConverterArgs, HuggingFaceORTGenAIConverterArgs, HuggingFaceOpenVINOConverterArgs,
    HuggingFaceGGUFMultimodalConverterArgs,
)


def _gguf_file(path: Path) -> None:
    with path.open('rb') as stream:
        if stream.read(4) != b'GGUF':
            raise ValueError(f'Not a GGUF artifact: {path}')


def gguf(source: Path, output: Path, args: HuggingFaceGGUFConverterArgs) -> None:
    """Use a provisioned llama.cpp conversion script with the current interpreter."""
    _checkpoint(source)
    if not args.conversion_script.is_file():
        raise FileNotFoundError(args.conversion_script)
    run_tool([sys.executable, str(args.conversion_script.resolve()), str(source),
              '--outfile', str(output), '--outtype', args.output_type])
    _gguf_file(output)


def quantize_gguf(source: Path, output: Path, args: GGUFModelQuantizerArgs) -> None:
    """Use the provisioned llama-quantize binary; never fetch tools at runtime."""
    _gguf_file(source)
    run_tool([str(args.quantize_executable.resolve()), str(source), str(output),
              args.quantization_method, str(args.threads)])
    _gguf_file(output)


def mlx(source: Path, output: Path, args: HuggingFaceMLXConverterArgs) -> None:
    """Use the MLX-LM library's maintained conversion API."""
    from mlx_lm import convert

    _checkpoint(source)
    convert(hf_path=str(source), mlx_path=str(output), quantize=args.quantize,
            q_bits=args.q_bits, q_group_size=args.q_group_size, trust_remote_code=False)
    _saved_checkpoint(output)


def mlx_quantize(source: Path, output: Path, args: MLXModelQuantizerArgs) -> None:
    """Quantize a full-precision local MLX checkpoint (no re-quantization)."""
    _checkpoint(source)
    config = json.loads((source / 'config.json').read_text(encoding='utf-8'))
    if config.get('quantization') or config.get('quantization_config'):
        raise ValueError('Start from a full-precision MLX checkpoint')
    mlx(source, output, HuggingFaceMLXConverterArgs(q_bits=args.q_bits, q_group_size=args.q_group_size))


def hf_executorch(source: Path, output: Path, args: HuggingFaceExecuTorchConverterArgs) -> None:
    """Use the upstream recommended Optimum ExecuTorch CLI."""
    _checkpoint(source)
    run_tool([str(executable('optimum-cli')), 'export', 'executorch', '--model', str(source),
              '--task', 'text-generation', '--recipe', args.recipe, '--output_dir', str(output)])
    require_files(output, '*.pte')
    from transformers import AutoTokenizer

    AutoTokenizer.from_pretrained(str(source), local_files_only=True, trust_remote_code=False).save_pretrained(str(output))


def hf_litert(source: Path, output: Path, args: HuggingFaceLiteRTConverterArgs) -> None:
    """Export using the upstream LiteRT Torch LLM CLI."""
    _checkpoint(source)
    tool = args.litert_executable or executable('litert-torch')
    if not tool.is_file():
        raise FileNotFoundError(tool)
    run_tool([str(tool.absolute()), 'export_hf', f'--model={source}', f'--output_dir={output}'])
    require_files(output, '*.litertlm')


def hf_onnx(source: Path, output: Path, args: HuggingFaceONNXConverterArgs) -> None:
    """Export a Hugging Face model with Optimum ONNX."""
    from optimum.exporters.onnx import main_export

    _checkpoint(source)
    main_export(str(source), output=output, task=args.task, local_files_only=True, trust_remote_code=False)
    require_files(output, '*.onnx')


def hf_genai(source: Path, output: Path, args: HuggingFaceORTGenAIConverterArgs) -> None:
    """Use the maintained ORT GenAI model builder (CPU)."""
    _checkpoint(source)
    run_tool([sys.executable, '-m', 'onnxruntime_genai.models.builder', '-m', str(source),
              '-o', str(output), '-p', args.precision, '-e', 'cpu'])
    require_files(output, '*.onnx')
    require_files(output, 'genai_config.json')
    if not (output / 'chat_template.jinja').is_file():
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(source), local_files_only=True, trust_remote_code=False)
        if isinstance(tokenizer.chat_template, str):
            (output / 'chat_template.jinja').write_text(tokenizer.chat_template, encoding='utf-8')



def hf_openvino(source: Path, output: Path, args: HuggingFaceOpenVINOConverterArgs) -> None:
    """Use the official Optimum Intel exporter with optional NNCF weight compression."""
    import torch

    _checkpoint(source)
    if not callable(getattr(torch.jit, 'trace', None)):
        raise RuntimeError("Optimum Intel causal export requires a Torch version with torch.jit.trace; "
                           "install the llm-openvino extra in its own conversion environment")
    run_tool([str(executable('optimum-cli')), 'export', 'openvino', '--model', str(source),
              '--task', 'text-generation-with-past', '--weight-format', args.weight_format, str(output)])
    require_files(output, '*.xml')
    require_files(output, '*.bin')
    if not (output / 'openvino_tokenizer.xml').is_file() or not (output / 'openvino_detokenizer.xml').is_file():
        raise RuntimeError("OpenVINO GenAI export requires tokenizer and detokenizer IR; install openvino-tokenizers")


def gguf_multimodal(source: Path, output: Path, args: HuggingFaceGGUFMultimodalConverterArgs) -> None:
    """Export text weights and a separately required multimodal projector."""
    _checkpoint(source)
    output.mkdir()
    text = output / 'model.gguf'
    projector = output / 'mmproj.gguf'
    command = [sys.executable, str(args.conversion_script.resolve()), str(source)]
    run_tool([*command, '--outfile', str(text), '--outtype', args.output_type])
    run_tool([*command, '--outfile', str(projector), '--outtype', 'f16', '--mmproj'])
    _gguf_file(text)
    _gguf_file(projector)

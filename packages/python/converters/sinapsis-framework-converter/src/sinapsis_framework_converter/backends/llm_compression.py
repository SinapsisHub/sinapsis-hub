"""Hugging Face model compression and merging backends."""
import json
from itertools import islice
from pathlib import Path
from typing import Any

from sinapsis_framework_converter.helpers.checkpoint import check_checkpoint as _checkpoint, check_saved_checkpoint as _saved_checkpoint
from sinapsis_framework_converter.helpers.tools import require_files
from sinapsis_framework_converter.schemas import (
    HuggingFaceModelQuantizerArgs, HuggingFaceModelOptimizerArgs, HuggingFaceModelMergerArgs,
    HuggingFaceBitsAndBytesQuantizerArgs, HuggingFaceQuarkQuantizerArgs,
)


def compress(source: Path, output: Path, args: HuggingFaceModelQuantizerArgs) -> None:
    """Run the LLM Compressor oneshot API, using a native recipe and local data."""
    from llmcompressor import oneshot
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _checkpoint(source)
    # Explicitly refuse remote code and non-Safetensors weights.
    model = AutoModelForCausalLM.from_pretrained(str(source), local_files_only=True,
                                               trust_remote_code=False, use_safetensors=True,
                                               device_map='auto', dtype='auto')
    tokenizer = AutoTokenizer.from_pretrained(str(source), local_files_only=True, trust_remote_code=False)
    kwargs = {}
    if args.calibration_dataset is not None:
        from datasets import load_dataset

        dataset = load_dataset('json', data_files=str(args.calibration_dataset), split='train')
        if 'text' not in dataset.column_names:
            raise ValueError('Calibration JSONL requires a text column')
        kwargs['dataset'] = dataset
    oneshot(model=model, tokenizer=tokenizer, recipe=str(args.recipe_path), output_dir=str(output),
            num_calibration_samples=args.num_calibration_samples, max_seq_length=args.max_seq_length,
            **kwargs)
    _saved_checkpoint(output)
    config = json.loads((output / 'config.json').read_text(encoding='utf-8'))
    if not config.get('quantization_config'):
        raise RuntimeError('LLM Compressor did not emit quantization metadata')


def _read_texts(path: Path, limit: int) -> list[str]:
    with path.open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in islice((line for line in stream if line.strip()), limit)]
    if not rows or any(not isinstance(row, dict) or not isinstance(row.get('text'), str) or not row['text'] for row in rows):
        raise ValueError('Calibration JSONL needs nonempty text fields')
    return [row['text'] for row in rows]


def modelopt(source: Path, output: Path, args: HuggingFaceModelOptimizerArgs) -> None:
    """Use ModelOpt presets, calibration and the current unified HF checkpoint exporter."""
    import torch
    import modelopt.torch.quantization as mtq
    from modelopt.torch.export import export_hf_checkpoint
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _checkpoint(source)
    if not torch.cuda.is_available():
        raise RuntimeError('ModelOpt route requires a compatible CUDA device')
    model = AutoModelForCausalLM.from_pretrained(str(source), local_files_only=True,
                                               trust_remote_code=False, use_safetensors=True,
                                               dtype='auto').to('cuda').eval()
    tokenizer = AutoTokenizer.from_pretrained(str(source), local_files_only=True, trust_remote_code=False)
    texts = _read_texts(args.calibration_dataset, args.num_calibration_samples)

    def forward_loop(calibration_model: Any) -> None:
        with torch.inference_mode():
            for text in texts:
                inputs = tokenizer(text, return_tensors='pt', truncation=True,
                                   max_length=args.max_seq_length).to('cuda')
                calibration_model(**inputs)

    model = mtq.quantize(model, getattr(mtq, args.quantization_scheme), forward_loop)
    export_hf_checkpoint(model, export_dir=str(output))
    tokenizer.save_pretrained(str(output))
    _saved_checkpoint(output)


def merge(source: Path, output: Path, args: HuggingFaceModelMergerArgs) -> None:
    """Merge trusted local Safetensors PEFT weights into a causal model."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _checkpoint(source)
    require_files(args.adapter_path, '*.safetensors')
    model = AutoModelForCausalLM.from_pretrained(str(source), local_files_only=True,
                                               trust_remote_code=False, use_safetensors=True, dtype='auto')
    merged = PeftModel.from_pretrained(model, str(args.adapter_path), local_files_only=True).merge_and_unload(safe_merge=True)
    merged.save_pretrained(str(output), safe_serialization=True)
    AutoTokenizer.from_pretrained(str(source), local_files_only=True, trust_remote_code=False).save_pretrained(str(output))
    _saved_checkpoint(output)


def bitsandbytes(source: Path, output: Path, args: HuggingFaceBitsAndBytesQuantizerArgs) -> None:
    """Use the maintained Transformers bitsandbytes integration and save the checkpoint."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    _checkpoint(source)
    config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                bnb_4bit_compute_dtype=torch.float32,
                                bnb_4bit_use_double_quant=args.double_quant) if args.bits == 4 else BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModelForCausalLM.from_pretrained(str(source), quantization_config=config,
                                               device_map='auto', local_files_only=True,
                                               trust_remote_code=False, use_safetensors=True)
    model.save_pretrained(str(output), safe_serialization=True)
    AutoTokenizer.from_pretrained(str(source), local_files_only=True, trust_remote_code=False).save_pretrained(str(output))
    _saved_checkpoint(output)


def quark(source: Path, output: Path, args: HuggingFaceQuarkQuantizerArgs) -> None:
    """Quantize checkpoint shards with the upstream file-to-file API."""
    from quark.torch import LLMTemplate, ModelQuantizer

    _checkpoint(source)
    config = json.loads((source / 'config.json').read_text(encoding='utf-8'))
    if config.get('quantization_config'):
        raise ValueError('Use an unquantized Hugging Face checkpoint for this route')
    template = LLMTemplate.get(config['model_type'])
    quant_config = template.get_config(scheme=args.scheme, exclude_layers=args.exclude_layers)
    ModelQuantizer(quant_config).direct_quantize_checkpoint(pretrained_model_path=str(source),
                                                           save_path=str(output), device=args.device)
    _saved_checkpoint(output)

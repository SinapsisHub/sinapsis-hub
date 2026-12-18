"""Apple conversion routes, with no Apple runtime imports until conversion is requested."""
from pathlib import Path
from typing import Any

from sinapsis_framework_converter.schemas.apple import (
    CoreAIModelOptimizerArgs, HuggingFaceAppleArgs, HuggingFaceCoreAIConverterArgs,
    HuggingFaceCoreMLConverterArgs, TorchCoreAIConverterArgs,
)


def _save_coreai(program: Any, output: Path, input_names: list[str], output_names: list[str]) -> None:
    from coreai_torch import TorchConverter, get_decomp_table

    if len(set(input_names)) != len(input_names) or len(set(output_names)) != len(output_names):
        raise ValueError("Input and output names must be unique")
    decomposed = program.run_decompositions(get_decomp_table())
    asset = TorchConverter().add_exported_program(decomposed, input_names=input_names,
                                                  output_names=output_names).to_coreai()
    asset.save_asset(output)


def torch_coreai(source: Path, output: Path, args: TorchCoreAIConverterArgs) -> None:
    from sinapsis_framework_converter.backends.pytorch import load_program

    _save_coreai(load_program(source), output, args.input_names, args.output_names)


def _hf_module(
    source: Path, args: HuggingFaceAppleArgs, *, eager_attention: bool = False
) -> tuple[Any, tuple[Any, ...], list[str], str]:
    """Load only supported HF tasks; no remote code or pickle weight fallback."""
    import numpy as np
    import torch
    from transformers import AutoModel, AutoModelForImageClassification, AutoModelForSequenceClassification

    if not source.is_dir():
        raise ValueError("Expected a local Hugging Face checkpoint directory")
    factories = {"text-classification": AutoModelForSequenceClassification,
                 "image-classification": AutoModelForImageClassification, "feature-extraction": AutoModel}
    names = ["pixel_values"] if args.task == "image-classification" else ["input_ids", "attention_mask"]
    with np.load(args.sample_inputs, allow_pickle=False) as data:
        if set(data.files) != set(names):
            raise ValueError(f"Expected representative inputs {names}")
        samples = tuple(torch.from_numpy(np.ascontiguousarray(data[n])) for n in names)
    field = "last_hidden_state" if args.task == "feature-extraction" else "logits"
    load_options = {"attn_implementation": "eager"} if eager_attention else {}
    model = factories[args.task].from_pretrained(
        str(source), local_files_only=True, trust_remote_code=False, use_safetensors=True, **load_options
    ).eval()
    if getattr(model.config, "is_encoder_decoder", False) or getattr(model.config, "is_decoder", False):
        raise ValueError("This route is for stateless encoder/classifier models, not LLM decoding")

    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, *values):
            return getattr(self.model(**dict(zip(names, values, strict=True)), return_dict=True), field)

    return Wrapper().eval(), samples, names, field


def hf_coreml(source: Path, output: Path, args: HuggingFaceCoreMLConverterArgs) -> None:
    """Use the stable TorchScript frontend for local HF encoders and classifiers."""
    import coremltools as ct
    import numpy as np
    import torch

    model, samples, names, field = _hf_module(source, args, eager_attention=True)
    # Core ML has no int64 tensor I/O. Normalize token IDs and masks before
    # capture, checking their values before narrowing rather than silently wrapping.
    normalized = []
    for name, sample in zip(names, samples, strict=True):
        if sample.dtype == torch.int64:
            info = np.iinfo(np.int32)
            if sample.numel() and (sample.min().item() < info.min or sample.max().item() > info.max):
                raise ValueError(f"Core ML input {name} cannot be represented as int32")
            sample = sample.to(torch.int32)
        normalized.append(sample)
    samples = tuple(normalized)
    with torch.no_grad():
        traced = torch.jit.trace(model, samples)
    inputs = [
        ct.TensorType(name=name, shape=tuple(sample.shape), dtype=sample.numpy().dtype.type)
        for name, sample in zip(names, samples, strict=True)
    ]
    result = ct.convert(
        traced, convert_to="mlprogram", inputs=inputs, outputs=[ct.TensorType(name=field)],
        minimum_deployment_target=getattr(ct.target, args.deployment_target),
        compute_precision=getattr(ct.precision, args.compute_precision.upper()),
    )
    result.save(str(output))


def hf_coreai(source: Path, output: Path, args: HuggingFaceCoreAIConverterArgs) -> None:
    import torch

    model, samples, names, field = _hf_module(source, args)
    _save_coreai(torch.export.export(model, samples, strict=False), output, names, [field])


def optimize_coreai(source: Path, output: Path, args: CoreAIModelOptimizerArgs) -> None:
    import coreai_opt as opt
    import torch
    from coreai_opt.palettization import KMeansPalettizer, KMeansPalettizerConfig

    model, samples, names, field = _hf_module(source, args)
    palettizer = KMeansPalettizer(model, KMeansPalettizerConfig.presets.w4())
    palettizer.prepare(samples)
    optimized = palettizer.finalize(backend=opt.ExportBackend.CoreAI)
    program = torch.export.export(optimized, samples, strict=False)
    _save_coreai(program, output, names, [field])

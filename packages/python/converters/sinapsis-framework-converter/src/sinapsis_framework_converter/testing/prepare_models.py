"""Explicitly prepare real pretrained fixtures in development environments.

No downloads occur during Template construction or ordinary tests. This command
is opt-in; model weights remain outside the wheel. See MODEL_TEST_MATRIX.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

HF_MODELS = {
    "qwen-small": ("Qwen/Qwen2.5-0.5B-Instruct", "models/qwen-small"),
    "smollm": ("HuggingFaceTB/SmolLM2-135M-Instruct", "models/smollm"),
    "qwen": ("Qwen/Qwen2.5-1.5B-Instruct", "models/qwen"),
    "vlm": ("Qwen/Qwen2.5-VL-3B-Instruct", "models/qwen-vl"),
    "gemma": ("google/gemma-3-1b-it", "models/gemma"),
    "distilbert": ("distilbert/distilbert-base-uncased-finetuned-sst-2-english", "models/distilbert"),
}


def save_npz(path: Path, **arrays) -> None:
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def download(root: Path, kind: str, revision: str | None) -> None:
    """Resolve a commit once, then retain it for repeat runs. No remote code."""
    from huggingface_hub import HfApi, snapshot_download
    repo, relative = HF_MODELS[kind]
    lock = root / "model-revisions.json"
    records = json.loads(lock.read_text()) if lock.exists() else {}
    sha = revision or records.get(repo) or HfApi().model_info(repo, revision="main").sha
    if not sha:
        raise RuntimeError(f"Could not resolve immutable revision for {repo}")
    # Resolve even a user-provided tag to its immutable commit.
    sha = HfApi().model_info(repo, revision=sha).sha
    if not sha:
        raise RuntimeError("No commit SHA returned")
    snapshot_download(repo_id=repo, revision=sha, local_dir=root / relative,
                      allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.tiktoken", "*.md"])
    records[repo] = sha
    lock.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")
    print(f"{repo}@{sha} -> {root / relative}")


def prepare_image(root: Path, image: Path, size: int, name: str) -> object:
    from PIL import Image
    target = root / "images" / name / "sample.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image) as source:
        rgb = source.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        rgb.save(target)
        return rgb.copy()


def mobile(root: Path, image: Path, cuda: bool) -> None:
    """Pretrained Torchvision MobileNetV2, single RGB image, NCHW FP32."""
    import numpy as np
    import torch
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

    rgb = prepare_image(root, image, 224, "mobilenet")
    data = np.asarray(rgb, dtype=np.float32) / np.float32(255)
    data = (data - np.array([0.485,0.456,0.406], dtype=np.float32)) / np.array([0.229,0.224,0.225], dtype=np.float32)
    data = np.ascontiguousarray(data.transpose(2,0,1)[None])
    model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2).eval()

    class Wrapper(torch.nn.Module):
        def __init__(self, network):
            super().__init__(); self.network = network
        def forward(self, images):
            return self.network(images)

    model = Wrapper(model).eval()
    tensor = torch.from_numpy(data)
    with torch.no_grad():
        logits = model(tensor).detach().numpy()
    torch.export.save(torch.export.export(model, (tensor,)), root / "models/mobilenet_v2.pt2")
    save_npz(root / "data/mobilenet_inputs.npz", images=data)
    save_npz(root / "data/mobilenet_reference.npz", logits=logits)
    if cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA fixture selected without CUDA")
        torch.export.save(torch.export.export(model.to("cuda"), (tensor.to("cuda"),)), root / "models/mobilenet_v2_cuda.pt2")


def glassbox(root: Path, image: Path) -> None:
    """Use the documented Glassbox YOLO export API, then CPU ORT raw reference.

    This compares the exported graph to TensorRT, not decoded boxes to PyTorch.
    Native Glassbox predict on the original photo provides a separate detection baseline.
    """
    import numpy as np
    import onnxruntime as ort
    from glassbox_yolo import GlassboxYOLO
    import dataclasses

    detector = GlassboxYOLO.from_pretrained("yolo11n", device="cpu")
    output = detector.export(output=str(root / "models/yolo11n.onnx"), imgsz=640, opset=18, dynamic=False, batch=1, device="cpu")
    rgb = prepare_image(root, image, 640, "yolo")
    tensor = np.ascontiguousarray((np.asarray(rgb, dtype=np.float32) / np.float32(255)).transpose(2,0,1)[None])
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    if len(session.get_inputs()) != 1:
        raise ValueError("Expected single-image Glassbox export")
    name = session.get_inputs()[0].name
    outputs = session.run(None, {name: tensor})
    save_npz(root / "data/yolo_inputs.npz", **{name: tensor})
    save_npz(root / "data/yolo_reference.npz", **dict(zip([p.name for p in session.get_outputs()], outputs, strict=True)))
    result = detector.predict(str(image))
    (root / "data/yolo_native_detections.json").write_text(json.dumps([dataclasses.asdict(x) for x in result], indent=2, default=str))
    print(f"Glassbox graph inputs: {name}; outputs: {[p.name for p in session.get_outputs()]}")


def distilbert(root: Path) -> None:
    """Real sentiment classifier and a fixed-length token/mask NPZ."""
    import torch
    import numpy as np
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    checkpoint = root / "models/distilbert"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True, use_safetensors=True, trust_remote_code=False).eval()
    tokens = tokenizer("This film is wonderful.", padding="max_length", max_length=16, truncation=True, return_tensors="pt")
    class Wrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__(); self.model = model
        def forward(self, input_ids, attention_mask):
            return self.model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True).logits
    wrapped = Wrapper(model).eval()
    args = (tokens["input_ids"], tokens["attention_mask"])
    with torch.no_grad():
        logits = wrapped(*args).numpy()
    save_npz(root / "data/distilbert_inputs.npz", input_ids=args[0].numpy(), attention_mask=args[1].numpy())
    save_npz(root / "data/distilbert_reference.npz", logits=logits)
    # Modern ONNX export of an encoder with MatMul weights, suitable for dynamic quantization.
    program = torch.export.export(wrapped, args, strict=False)
    torch.onnx.export(program, (), str(root / "models/distilbert.onnx"), dynamo=True,
                      opset_version=18, external_data=False, input_names=["input_ids","attention_mask"], output_names=["logits"])
    import onnx
    onnx.checker.check_model(str(root / "models/distilbert.onnx"))


def keras_mobile(root: Path, image: Path) -> None:
    """Distinct Keras ImageNet MobileNetV2; NHWC [-1,1], probabilities."""
    import numpy as np
    import tensorflow as tf
    from tensorflow import keras
    rgb = prepare_image(root, image, 224, "keras")
    tensor = (np.asarray(rgb, dtype=np.float32)[None] / np.float32(127.5)) - np.float32(1)
    net = keras.applications.MobileNetV2(weights="imagenet", input_shape=(224,224,3), include_top=True)
    images = keras.Input(shape=(224,224,3), batch_size=1, name="images")
    model = keras.Model(images, net(images, training=False))
    model.save(root / "models/mobilenet_v2.keras")
    save_npz(root / "data/keras_inputs.npz", images=tensor)
    save_npz(root / "data/keras_reference.npz", probabilities=model(tensor, training=False).numpy())
    # Small synthetic variations of the user's photo for conversion smoke only, not accuracy calibration.
    save_npz(root / "data/keras_calibration.npz", images=np.concatenate([np.clip(tensor + np.float32(i/40),-1,1) for i in range(-4,4)]))


def adapter(root: Path) -> None:
    """Nonzero deterministic PEFT adapter on the real Qwen base (merge smoke only)."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(root / "models/qwen", local_files_only=True,
                                               use_safetensors=True, trust_remote_code=False, dtype="auto")
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj","v_proj"], task_type="CAUSAL_LM"))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.fill_(0.001)
    model.save_pretrained(root / "models/qwen-adapter", safe_serialization=True)


def support_files(root: Path) -> None:
    """Small, deterministic calibration corpus and native recipes for smoke tests."""
    from importlib.resources import as_file, files
    with as_file(files("sinapsis_framework_converter").joinpath("recipes")) as source:
        shutil.copytree(source, root / "recipes", dirs_exist_ok=True)
    subjects = ["the water cycle", "a bicycle", "a train timetable", "a solar panel", "a camera", "a poem", "a recipe", "a tree",
                "Python lists", "a map", "a piano", "a library", "a garden", "a bridge", "the Moon", "an eclipse"]
    questions = ["Explain {s} in plain English.", "List three facts about {s}.", "Write a concise question about {s}.", "Describe a useful application of {s}.",
                 "What should a beginner know about {s}?", "Summarize {s} in two sentences.", "Give an example involving {s}.", "Compare two ways to learn about {s}."]
    path = root / "data/calibration.jsonl"
    path.write_text("\n".join(json.dumps({"text": q.format(s=s)}) for q in questions for s in subjects) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=[*HF_MODELS, "mobile", "glassbox", "keras", "distilbert-inputs", "adapter", "support"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--image", type=Path, help="A representative local photo, ideally of objects for YOLO")
    parser.add_argument("--revision", help="HF commit/tag; resolved and recorded before downloading")
    parser.add_argument("--cuda", action="store_true", help="Also export the MobileNet program on CUDA")
    args = parser.parse_args(); root = args.root.resolve()
    for name in ("models", "data", "artifacts"):
        (root / name).mkdir(parents=True, exist_ok=True)
    if args.kind in HF_MODELS:
        download(root, args.kind, args.revision)
    elif args.kind in ("mobile", "glassbox", "keras"):
        if args.image is None:
            parser.error("--image is required for this vision fixture")
        image = args.image.resolve(strict=True)
        if args.kind == "mobile": mobile(root, image, args.cuda)
        elif args.kind == "glassbox": glassbox(root, image)
        else: keras_mobile(root, image)
    elif args.kind == "distilbert-inputs": distilbert(root)
    elif args.kind == "adapter": adapter(root)
    else: support_files(root)


if __name__ == "__main__":
    main()

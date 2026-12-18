"""Real framework lifecycle and selectable hardware-backed numerical test."""
import json
import os
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.integration
def test_template_lifecycle(monkeypatch):
    pytest.importorskip("sinapsis")
    from sinapsis.data_transport import DataContainer
    from sinapsis.template import TemplateMetadata
    from sinapsis_tensorrt.templates import TensorRTInference
    import yaml
    from importlib.resources import files

    item = yaml.safe_load(files("sinapsis_tensorrt").joinpath("configs/tensorrtinference.yaml").read_text())["templates"][-1]
    attrs = item["attributes"] | {"metadata": TemplateMetadata(template_instance_name="Infer", agent_name="test")}
    calls = []
    class Runtime:
        def run(self, inputs):
            calls.append("run")
            return {"y": inputs["images"] + 1}
        def close(self):
            calls.append("close")
    def load(_):
        calls.append("load")
        return Runtime()
    monkeypatch.setattr(TensorRTInference, "load_runtime", load)
    instance = TensorRTInference(attrs)
    empty = DataContainer()
    assert instance.execute(empty) is empty and not calls
    from sinapsis.data_transport import ImagePacket, TextPacket
    for _ in range(2):
        image = ImagePacket(content=np.ones((1, 2), dtype=np.float32))
        text = TextPacket(content="unrelated")
        container = DataContainer(images=[image], texts=[text])
        assert instance.execute(container) is container
        assert container.images[0] is image and container.texts[0] is text
        np.testing.assert_array_equal(image.content, [[2, 2]])
        assert not container.generic_data
    assert calls == ["load", "run", "run"]
    instance._shut_down()
    instance._shut_down()
    assert calls[-1] == "close" and calls.count("close") == 1


@pytest.mark.integration
def test_real_runtime():
    """Set SINAPSIS_TEST_PACKAGE, MODEL, INPUTS, REFERENCE, OPTIONS; selected test never skips SDK failures."""
    if os.getenv("SINAPSIS_TEST_PACKAGE") != "sinapsis-tensorrt" or not os.getenv("SINAPSIS_TEST_INPUTS"):
        pytest.skip("Select a real backend with SINAPSIS_TEST_PACKAGE")
    from sinapsis_tensorrt.runtime import ModelRuntime

    model = Path(os.environ["SINAPSIS_TEST_MODEL"]).resolve(strict=True)
    options = json.loads(os.getenv("SINAPSIS_TEST_OPTIONS", "{}"))
    with np.load(os.environ["SINAPSIS_TEST_INPUTS"], allow_pickle=False) as data:
        inputs = {name: data[name] for name in data.files}
    with np.load(os.environ["SINAPSIS_TEST_REFERENCE"], allow_pickle=False) as data:
        reference = {name: data[name] for name in data.files}
    runtime = ModelRuntime(model, **options)
    try:
        first = runtime.run(inputs)
        snapshot = {name: value.copy() for name, value in first.items()}
        second = runtime.run(inputs)
        assert first.keys() == reference.keys() == second.keys()
        for name in reference:
            np.testing.assert_allclose(first[name], snapshot[name])
            np.testing.assert_allclose(second[name], reference[name],
                rtol=float(os.getenv("SINAPSIS_TEST_RTOL", "0.001")), atol=float(os.getenv("SINAPSIS_TEST_ATOL", "0.0001")))
    finally:
        runtime.close()


def _iou(box, boxes):
    intersection = np.maximum(np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2]), 0).prod(axis=1)
    union = (box[2:] - box[:2]).prod() + (boxes[:, 2:] - boxes[:, :2]).prod(axis=1) - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def _decode_yolo(output, confidence=0.25, nms_iou=0.45):
    """Test-only decoder for the raw COCO YOLO11 detection fixture, not a runtime API."""
    output = np.asarray(output, dtype=np.float32)
    assert output.shape == (1, 84, 8400), "Expected raw YOLO11 COCO xywh + 80 class probabilities"
    assert np.isfinite(output).all(), "Non-finite detector output"
    rows = output[0].T
    probabilities = rows[:, 4:]
    assert probabilities.min() >= -1e-3 and probabilities.max() <= 1.001, "Expected class probabilities, not logits"
    classes = probabilities.argmax(axis=1)
    scores = probabilities.max(axis=1)
    keep = (scores >= confidence) & (rows[:, 2] > 0) & (rows[:, 3] > 0)
    coords, scores, classes = rows[keep, :4], scores[keep], classes[keep]
    boxes = np.concatenate((coords[:, :2] - coords[:, 2:] / 2, coords[:, :2] + coords[:, 2:] / 2), axis=1)
    boxes = np.clip(boxes, 0, 640)
    valid = np.all(boxes[:, 2:] > boxes[:, :2], axis=1)
    boxes, scores, classes = boxes[valid], scores[valid], classes[valid]
    order = np.argsort(-scores, kind="stable")
    selected = []
    while order.size and len(selected) < 300:
        index = order[0]
        selected.append(index)
        remaining = order[1:]
        suppress = (classes[remaining] == classes[index]) & (_iou(boxes[index], boxes[remaining]) > nms_iou)
        order = remaining[~suppress]
    selected = np.asarray(selected, dtype=np.intp)
    return boxes[selected], scores[selected], classes[selected]


def _assert_yolo_agreement(actual, expected):
    """Single-image detector agreement gate, not a ground-truth mAP evaluation."""
    actual = np.asarray(actual, dtype=np.float32)
    expected = np.asarray(expected, dtype=np.float32)
    ref_boxes, ref_scores, ref_classes = _decode_yolo(expected)
    boxes, scores, classes = _decode_yolo(actual)
    assert len(ref_boxes), "Choose a held-out test image containing a reference detection"
    # One-to-one, class-aware matching in descending reference confidence order.
    unused = set(range(len(boxes)))
    matches = []
    for ref_box, ref_score, ref_class in zip(ref_boxes, ref_scores, ref_classes, strict=True):
        candidates = sorted(i for i in unused if classes[i] == ref_class)
        if not candidates:
            continue
        overlaps = _iou(ref_box, boxes[candidates])
        best = int(overlaps.argmax())
        idx = candidates[best]
        if overlaps[best] >= 0.75:
            unused.remove(idx)
            matches.append((float(overlaps[best]), float(abs(ref_score - scores[idx]))))
    recall = len(matches) / len(ref_boxes)
    precision = len(matches) / len(boxes) if len(boxes) else 0.0
    max_score_error = max((error for _, error in matches), default=1.0)
    diagnostics = {
        "reference_detections": len(ref_boxes), "candidate_detections": len(boxes),
        "matched": len(matches), "agreement_recall": recall, "agreement_precision": precision,
        "min_matched_iou": min((iou for iou, _ in matches), default=0.0),
        "max_matched_confidence_error": max_score_error,
        "raw_coordinate_mae_px": float(np.abs(actual[:, :4] - expected[:, :4]).mean()),
        "raw_score_mae": float(np.abs(actual[:, 4:] - expected[:, 4:]).mean()),
    }
    print(json.dumps(diagnostics, indent=2))
    assert recall >= 0.90 and precision >= 0.90 and max_score_error <= 0.10, diagnostics


def _synthetic_yolo():
    output = np.zeros((1, 84, 8400), dtype=np.float32)
    output[0, :4, 0] = [100, 120, 40, 50]
    output[0, 4, 0] = 0.9
    # Overlapping, lower-scoring duplicate must be suppressed by class-aware NMS.
    output[0, :4, 1] = [101, 121, 40, 50]
    output[0, 4, 1] = 0.8
    return output


def test_yolo_precision_agreement_identical_and_small_drift():
    reference = _synthetic_yolo()
    candidate = reference.copy()
    candidate[0, 0, 0] += 1
    candidate[0, 4, 0] -= 0.01
    assert len(_decode_yolo(reference)[0]) == 1
    _assert_yolo_agreement(candidate, reference)


@pytest.mark.parametrize("failure", ["class", "missing", "nonfinite", "box", "confidence"])
def test_yolo_precision_agreement_rejects_bad_outputs(failure):
    reference = _synthetic_yolo()
    candidate = reference.copy()
    if failure == "class":
        candidate[0, 4, :2] = 0
        candidate[0, 5, :2] = [0.9, 0.8]
    elif failure == "missing":
        candidate[0, 4, :2] = 0
    elif failure == "nonfinite":
        candidate[0, 0, 0] = np.nan
    elif failure == "box":
        candidate[0, 0, :2] += 300
    else:
        candidate[0, 4, :2] = [0.5, 0.4]
    with pytest.raises(AssertionError):
        _assert_yolo_agreement(candidate, reference)


@pytest.mark.integration
@pytest.mark.parametrize("image_template", [False, True])
def test_real_model_packets(image_template):
    if os.getenv("SINAPSIS_TEST_PACKAGE") != "sinapsis-tensorrt" or not os.getenv("SINAPSIS_TEST_FIXTURES"):
        pytest.skip("Select package and prepared fixture directory")
    from importlib.resources import files
    import yaml
    from sinapsis.data_transport import DataContainer, ImagePacket, TextPacket
    from sinapsis.template import TemplateMetadata
    from sinapsis_tensorrt import templates

    root = Path(os.environ["SINAPSIS_TEST_FIXTURES"]).resolve(strict=True)
    config = "tensorrt" + ("imageinference.yaml" if image_template else "inference.yaml")
    item = yaml.safe_load(files("sinapsis_tensorrt").joinpath("configs", config).read_text())["templates"][-1]
    attrs = item["attributes"]
    variant = os.getenv("SINAPSIS_TEST_TRT_VARIANT", "fp32")
    assert variant in {"fp32", "tf32", "fp16", "int8", "fp8"}, f"Unknown TensorRT fixture variant: {variant}"
    default_model = root / attrs["model_path"]
    if variant != "fp32":
        default_model = default_model.with_name(f"yolo11n_{variant}.engine")
    attrs["model_path"] = str(Path(os.environ.get("SINAPSIS_TEST_MODEL", default_model)).resolve(strict=True))
    assert Path(attrs["model_path"]).name == default_model.name, "Engine filename conflicts with selected precision variant"
    attrs.update(json.loads(os.getenv("SINAPSIS_TEST_TEMPLATE_OPTIONS", "{}")))
    with np.load(root / "data/yolo_inputs.npz", allow_pickle=False) as data:
        assert len(data.files) == 1
        input_name = os.getenv("SINAPSIS_TEST_INPUT_NAME", data.files[0])
        tensor = data[data.files[0]]
    with np.load(root / "data/yolo_reference.npz", allow_pickle=False) as data:
        assert len(data.files) == 1, "Use a task-specific postprocessor for multi-output models"
        expected = data[data.files[0]]
    if image_template:
        attrs["input_name"] = input_name
        content = tensor[0] if "yolo" == "keras" else tensor[0].transpose(1, 2, 0)
    else:
        attrs["input_bindings"] = {input_name: {"collection": "images"}}
        content = tensor
    attrs["metadata"] = TemplateMetadata(template_instance_name="Infer", agent_name="model_test")
    instance = getattr(templates, item["class_name"])(attrs)
    packets = [ImagePacket(content=content.copy()), ImagePacket(content=content.copy())]
    text = TextPacket(content="unchanged")
    container = DataContainer(images=packets, texts=[text])
    if os.getenv("SINAPSIS_TEST_PREPROCESSING") == "1":
        import cv2
        from sinapsis.data_transport import ImageColor
        from sinapsis_generic_data_tools import templates as generic_tools
        from sinapsis_tensor_tools import templates as tensor_tools
        photo = cv2.imread(str(root / "images/yolo/sample.png"))
        assert photo is not None
        for packet in packets:
            packet.content = photo.copy()
            # cv2.imread returns BGR, unlike FolderImageDatasetCV2 (RGB).
            packet.color_space = ImageColor.BGR
        config_data = yaml.safe_load(files("sinapsis_tensorrt").joinpath("configs", config).read_text())
        for step in config_data["templates"][2:-1]:
            namespace = generic_tools if step["class_name"] == "ImageColorConversionNumpy" else tensor_tools
            transform = getattr(namespace, step["class_name"])(step["attributes"] | {
                "metadata": TemplateMetadata(template_instance_name=step["template_name"], agent_name="model_test")})
            assert transform.execute(container) is container
        for packet in packets:
            assert packet.color_space == ImageColor.RGB
            np.testing.assert_allclose(packet.content, content, rtol=1e-5, atol=1e-6)
    try:
        assert instance.execute(container) is container
        assert all(actual is original for actual, original in zip(container.images, packets, strict=True))
        assert container.texts[0] is text and not container.generic_data
        for packet in packets:
            if variant == "fp32":
                np.testing.assert_allclose(packet.content, expected,
                    rtol=float(os.getenv("SINAPSIS_TEST_RTOL", "0.01")),
                    atol=float(os.getenv("SINAPSIS_TEST_ATOL", "0.001")))
            else:
                assert packet.content.dtype == expected.dtype, "Keep the FP32 engine I/O contract for this fixture"
                _assert_yolo_agreement(packet.content, expected)
        saved = packets[0].content.copy()
        instance.execute(DataContainer(images=[ImagePacket(content=content.copy())]))
        np.testing.assert_array_equal(packets[0].content, saved)
    finally:
        instance._shut_down()


@pytest.mark.gpu
@pytest.mark.integration
def test_device_output_ownership_and_dlpack():
    """Opt in on CUDA: verify independently owned outputs, even after runtime close."""
    if os.getenv("SINAPSIS_TEST_CUDA_INTEROP") != "1":
        pytest.skip("Select the CUDA DLPack ownership gate")
    import torch
    from sinapsis.data_transport import DataContainer, ImagePacket
    from sinapsis.template import TemplateMetadata
    from sinapsis_tensor_tools.templates import DLPackToTorch, TorchToNumPy
    from sinapsis_tensorrt.runtime import ModelRuntime
    root = Path(os.environ["SINAPSIS_TEST_FIXTURES"]).resolve(strict=True)
    with np.load(root / "data/yolo_inputs.npz", allow_pickle=False) as data:
        inputs = {name: data[name] for name in data.files}
    with np.load(root / "data/yolo_reference.npz", allow_pickle=False) as data:
        reference = {name: data[name] for name in data.files}
    runtime = ModelRuntime(root / "artifacts/yolo11n.engine", offload_to_numpy=False)
    try:
        outputs = runtime.run(inputs)
        tensors = {name: torch.from_dlpack(value) for name, value in outputs.items()}
        first = {name: value.clone() for name, value in tensors.items()}
        # An independent invocation using direct same-device DLPack inputs.
        second = runtime.run({name: torch.from_numpy(value).to("cuda") for name, value in inputs.items()})
        for name, value in tensors.items():
            torch.testing.assert_close(value, first[name])
            assert value.data_ptr() != torch.from_dlpack(second[name]).data_ptr()
    finally:
        runtime.close()
    for name, value in tensors.items():
        np.testing.assert_allclose(value.cpu().numpy(), reference[name], rtol=0.01, atol=0.001)
    output = next(iter(outputs.values()))
    container = DataContainer(images=[ImagePacket(content=output)])
    to_torch = DLPackToTorch({"metadata": TemplateMetadata(template_instance_name="Torch", agent_name="test")})
    to_numpy = TorchToNumPy({"metadata": TemplateMetadata(template_instance_name="NumPy", agent_name="test")})
    assert to_torch.execute(container) is container
    assert container.images[0].content.is_cuda
    assert to_numpy.execute(container) is container
    np.testing.assert_allclose(container.images[0].content, next(iter(reference.values())), rtol=0.01, atol=0.001)

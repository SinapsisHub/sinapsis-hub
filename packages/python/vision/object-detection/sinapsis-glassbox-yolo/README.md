
<h1 align="center">
<br>
<a href="https://sinapsis.tech/">
  <img
    src="https://github.com/SinapsisHub/brand-resources/blob/main/public/logo/sinapsis-logo-horizontal-dark-brand.png?raw=true"
    alt="Sinapsis"
    width="300">
</a>
 
<br>
Sinapsis Glassbox YOLO
<br>
</h1>




Object detection, training, validation and ONNX export Templates for [Sinapsis](https://docs.sinapsis.tech/), powered by [Glassbox YOLO](https://github.com/hlreicha/glassbox-yolo), a from-scratch YOLO11 implementation. Compose detectors with existing readers, writers, visualizers and other Templates without invoking a subprocess or depending on detector internals.

## Templates

| Template | Input | Output |
| --- | --- | --- |
| `GlassboxYOLOInference` | Image packets and optionally an upstream training result | Image annotations with class, confidence and pixel bounding boxes |
| `GlassboxYOLOTrain` | Dataset YAML configured in the Template | Training metrics and checkpoint paths in `generic_data` |
| `GlassboxYOLOVal` | Official model or local/trained checkpoint and dataset | Validation metrics in `generic_data` |
| `GlassboxYOLOExport` | Official model or local/trained checkpoint | ONNX file and path in `generic_data` |

## Installation

Python 3.13 is required. Once this integration and the compatible Glassbox YOLO release are published, install in an existing uv project:

```bash
uv add sinapsis-glassbox-yolo
```

For the local CLI and example reader/drawer/writer Templates:

```bash
uv add 'sinapsis-glassbox-yolo[demo]'
```

For ONNX export, install the optional dependencies:

```bash
uv add 'sinapsis-glassbox-yolo[demo,export]'
```

For a new application, first run `uv init --python '>=3.13,<3.14' my-detector` and change to that directory. No source checkout is required for the published packages. The dependency is `glassbox-yolo>=0.1.0,<0.2` with the `glassbox_yolo` public API; the original `yolo` API is not supported. Until the compatible release is available, see [CONTRIBUTING.md](CONTRIBUTING.md) for local testing with the refactored detector.

## Quick start: pretrained inference

Create `inference.yaml` in your own project:

```yaml
agent:
  name: detect_objects
  attributes:
    agent_mode: generator
    
templates:
  - template_name: InputTemplate
    class_name: InputTemplate
    attributes: {}
    
  - template_name: Images
    class_name: FolderImageDatasetCV2
    template_input: InputTemplate
    attributes:
        root_dir: /root/data/dir/
        data_dir: my_images/
        pattern: '**/*'
        shuffle_data: false
        samples_to_load: -1
        load_on_init: false

  - template_name: Detect
    class_name: GlassboxYOLOInference
    template_input: Images
    attributes:
        weights: yolo11n
        device: auto
        batch_size: 8
        conf_threshold: 0.25
        
  - template_name: Draw
    class_name: BBoxDrawer
    template_input: Detect
    attributes:
        draw_confidence: true
        draw_extra_labels: true
        
  - template_name: Save
    class_name: ImageSaver
    template_input: Draw
    attributes:
        save_dir: output
        root_dir: dataset
```

Put images in ` /root/data/dir/my_images/`, then run:

```bash
sinx-venv jobs run inference.yaml
```

Choose `yolo11n` or `yolo11s` to download verified official PyTorch weights on first use, or specify a local `.pt` checkpoint. Downloads, checksums, offline mode and cache paths are managed by Glassbox YOLO itself. The integration neither downloads its own copy nor bundles any model weights.

```bash
export GLASSBOX_YOLO_CACHE_DIR=/opt/models/glassbox-yolo
export GLASSBOX_YOLO_OFFLINE=1  # Set only after provisioning the required weights.
```

## Inference attributes

| Attribute | Default | Description |
| --- | --- | --- |
| `weights` | None | Official model identifier or local trainer checkpoint |
| `weights_generic_key` | None | Upstream training instance name; mutually exclusive with `weights` |
| `device` | `auto` | PyTorch device (`cpu`, `cuda:0`, etc.) |
| `use_ema` | `true` | Prefer EMA weights |
| `imgsz` | None | Checkpoint image size; explicit values must be multiples of 32 |
| `conf_threshold` | `0.25` | Minimum confidence |
| `iou_threshold` | `0.45` | NMS IoU threshold |
| `max_detections` | `300` | Limit per image |
| `batch_size` | `8` | Maximum images per forward pass |
| `labels_to_keep` | None | Exact class names; `[]` retains no detections |
| `default_color_space` | `RGB` | Fallback channel order when packet metadata is missing |

Image content must be uint8, grayscale or RGB/BGR/RGBA/BGRA. Grayscale is expanded and alpha removed; unsupported color spaces, shapes or dtypes fail explicitly. The detector is initialized on the first nonempty input, and reused. Existing annotations and pixels are preserved; new `ImageAnnotations` are appended to each input packet. Boxes are in original-image pixel coordinates (`x`, `y`, `w`, `h`), with `label`, `label_str`, `confidence_score` and `area`. No intermediate images are saved by the inference Template itself.

## Training and fine-tuning

Prepare a YOLO-format dataset with `images/train`, `images/val`, `labels/train` and `labels/val`. Each label row contains the class index and normalized `x_center y_center width height`. For example, `dataset/data.yaml`:

```yaml
path: /absolute/path/to/dataset
train: images/train
val: images/val
names:
  0: red
  1: green
```

Create `train.yaml`:

```yaml
agent:
  name: fine_tune_detector

templates:
  - template_name: InputTemplate
    class_name: InputTemplate
    attributes: {}
  - template_name: Train
    class_name: GlassboxYOLOTrain
    template_input: InputTemplate
    attributes:
      config:
        model: yolo11s.yaml
        pretrained: yolo11s
        data: dataset/data.yaml
        epochs: 50
        batch_size: 16
        imgsz: 640
        workers: 0
        device: auto
        project: runs
        name: my_detector
        seed: 42
        extra:
          nc: 2
```

```bash
uv run sinx-venv jobs run train.yaml
```

The nested `config` uses the detector library's validated training schema directly, including optimizer, scheduler, augmentations, EMA, transfer policy and resume settings. Set `pretrained: null` to train from scratch. Use `resume: /path/to/last.pt` to resume an existing run. The integration defaults to `workers: 0` and `export_onnx: false` so that training can run without extra export packages or spawning workers. Increase workers if appropriate for your execution environment.

Training runs synchronously and once per Agent by default (`n_times_execute: 1`). It writes JSON-compatible metrics and absolute checkpoint paths (`best_model`, `last_model`) under `generic_data["Train"]`. For downstream consumers leave saving and validation enabled so that `best_model` is available. No incoming image packets are consumed by training.

## Validate, export and infer with a trained model

Append the following Templates to the training Agent, after `Train`:

```yaml
  - template_name: Validate
    class_name: GlassboxYOLOVal
    template_input: Train
    attributes:
      weights_generic_key: Train
      data: dataset/data.yaml
      batch_size: 16
      device: auto
  - template_name: Export
    class_name: GlassboxYOLOExport
    template_input: Validate
    attributes:
      weights_generic_key: Train
      output: output/my_detector.onnx
      imgsz: 640
      device: cpu
      dynamic: false
```

Validation also accepts `weights` directly; `imgsz`, `workers`, `use_ema` and `per_class` are configurable. Its metrics include precision, recall, mAP50 and mAP50-95. Export requires the `export` extra and stores `onnx_model` and `checkpoint` in its own generic-data entry. It supports configurable opset, dynamic axes, batch size and simplification. Export does not implement an ONNX inference backend. Both Templates run once by default.

To use the trained detector later, configure `weights: runs/my_detector/train/weights/best.pt` in the inference Agent, or connect inference downstream of training using `weights_generic_key: Train`. If the upstream result supplies a newer checkpoint revision at the same path, the detector reloads. Later inputs without a training result reuse the loaded model. Resetting the Template releases it and the next nonempty input requires a checkpoint source again.

## Packaged example Agents

The examples are included as package resources under `sinapsis_glassbox_yolo/configs`, not as development files. To copy them to your current project, run:

```bash
uv run python - <<'PY'
from importlib.resources import files
from pathlib import Path

output = Path("agents")
output.mkdir(exist_ok=True)
for config in files("sinapsis_glassbox_yolo").joinpath("configs").iterdir():
    if config.name.endswith(".yaml"):
        (output / config.name).write_bytes(config.read_bytes())
PY
```

| Agent | Purpose |
| --- | --- |
| `glassbox_yolo_inference.yaml` | Official YOLO11s inference and annotated baseline output |
| `glassbox_yolo_train.yaml` | Fine-tune YOLO11s on a custom dataset |
| `glassbox_yolo_val.yaml` | Validate the saved custom checkpoint |
| `glassbox_yolo_export.yaml` | Export an official model |
| `glassbox_yolo_train_val_inference.yaml` | Fine-tune, validate, export and annotate with the trained model |

With a prepared dataset and the demo/export extras, run these two Agents on the same `dataset/input` images to compare pretrained and fine-tuned outputs:

```bash
sinx-venv jobs run agents/glassbox_yolo_inference.yaml
sinx-venv jobs run agents/glassbox_yolo_train_val_inference.yaml
```

Results go to `output/baseline` and `output/fine_tuned`. The dataset, training duration and quality determine whether fine-tuning improves detections; this example does not guarantee an improvement. For a quantitative comparison, evaluate on a held-out dataset with the appropriate class mapping.


## Documentation

- [Sinapsis documentation](https://docs.sinapsis.tech/)
- [Tutorials and examples](https://docs.sinapsis.tech/docs/latest/tutorials)
- [Sinapsis website](https://sinapsis.tech/)
- [Glassbox YOLO](https://github.com/hlreicha/glassbox-yolo)

## License

Sinapsis open-source components are available under your choice of the [MIT License](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE), unless otherwise noted.

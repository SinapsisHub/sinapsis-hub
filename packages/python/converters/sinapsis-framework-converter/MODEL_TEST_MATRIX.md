# Real model test matrix

These reference workloads support reproducible model conversion and inference checks. Verify compatibility and numerical agreement on the intended SDK and device. Run only one backend environment at a time, Python 3.13+. No model weights are included.

| Template / route | Model | Preparation | Source → output | Target | Downstream acceptance |
|---|---|---|---|---|---|
| `CoreAIModelOptimizer` / `coreai-optimize` | DistilBERT SST-2 | distilbert + distilbert-inputs | `models/distilbert` → `artifacts/distilbert_w4.aimodel` | Apple Silicon / Core AI beta | palettized logits/predicted label |
| `CoreMLModelOptimizer` / `coreml-optimize` | MobileNetV2 (Torchvision ImageNet V2) | torch-coreml | `artifacts/mobilenet_v2.mlpackage` → `artifacts/mobilenet_v2_int8.mlpackage` | macOS validation | Core ML quantized logits/top-k |
| `GGUFModelQuantizer` / `gguf-quantize` | Qwen2.5-1.5B-Instruct | hf-gguf + pinned llama-quantize | `artifacts/qwen-f16.gguf` → `artifacts/qwen-q4.gguf` | CPU | llama.cpp generated response |
| `HuggingFaceBitsAndBytesQuantizer` / `hf-bitsandbytes` | Qwen2.5-1.5B-Instruct | qwen | `models/qwen` → `artifacts/qwen-bnb` | supported CUDA | Transformers generation with quantized weights |
| `HuggingFaceModelQuantizer` / `hf-compressed` | Qwen2.5-1.5B-Instruct | qwen + support | `models/qwen` → `artifacts/qwen-compressed` | CUDA | vLLM loading and generation; compressed tensor metadata |
| `HuggingFaceCoreAIConverter` / `hf-coreai` | DistilBERT SST-2 | distilbert + distilbert-inputs | `models/distilbert` → `artifacts/distilbert.aimodel` | Apple Silicon / Core AI beta | stateless logits |
| `HuggingFaceCoreMLConverter` / `hf-coreml` | DistilBERT SST-2 | distilbert + distilbert-inputs | `models/distilbert` → `artifacts/distilbert.mlpackage` | macOS validation | stateless logits with token IDs and mask |
| `HuggingFaceExecuTorchConverter` / `hf-executorch` | Qwen2.5-1.5B-Instruct | qwen | `models/qwen` → `artifacts/qwen-executorch` | CPU / mobile | upstream ExecuTorch text runner; model support gate |
| `HuggingFaceGGUFConverter` / `hf-gguf` | Qwen2.5-1.5B-Instruct | qwen + pinned llama.cpp | `models/qwen` → `artifacts/qwen-f16.gguf` | CPU | llama.cpp generation, tokenizer |
| `HuggingFaceGGUFMultimodalConverter` / `hf-gguf-mmproj` | Qwen2.5-VL-3B-Instruct | vlm + pinned llama.cpp | `models/qwen-vl` → `artifacts/qwen-vl-gguf` | CPU conversion / VLM runtime | llama.cpp multimodal generation, both GGUF artifacts |
| `HuggingFaceLiteRTConverter` / `hf-litert` | Gemma 3 1B IT | gemma (accept model terms) | `models/gemma` → `artifacts/gemma-litert` | supported LiteRT-LM host | LiteRT-LM generated response; upstream model support gate |
| `HuggingFaceModelMerger` / `hf-merge` | Qwen2.5-1.5B-Instruct | qwen + adapter | `models/qwen` → `artifacts/qwen-merged` | CPU / GPU | merged vs unmerged PEFT logits |
| `HuggingFaceMLXConverter` / `hf-mlx` | Qwen2.5-1.5B-Instruct | qwen | `models/qwen` → `artifacts/qwen-mlx-fp` | Apple Silicon | MLX generation before quantization |
| `HuggingFaceModelOptimizer` / `hf-modelopt` | Qwen2.5-1.5B-Instruct | qwen + support | `models/qwen` → `artifacts/qwen-modelopt` | CUDA (FP8 hardware for inference) | vLLM ModelOpt checkpoint generation |
| `HuggingFaceONNXConverter` / `hf-onnx` | Qwen2.5-1.5B-Instruct | qwen | `models/qwen` → `artifacts/qwen-onnx` | CPU / GPU | Optimum ONNX generation |
| `HuggingFaceOpenVINOConverter` / `hf-openvino` | Qwen2.5-1.5B-Instruct | qwen | `models/qwen` → `artifacts/qwen-openvino` | Intel / CPU | OpenVINO GenAI generation |
| `HuggingFaceORTGenAIConverter` / `hf-ort-genai` | Qwen2.5-1.5B-Instruct | qwen | `models/qwen` → `artifacts/qwen-ort-genai` | CPU | ORT GenAI generation; builder architecture gate |
| `HuggingFaceQuarkQuantizer` / `hf-quark` | Qwen2.5-1.5B-Instruct | qwen | `models/qwen` → `artifacts/qwen-quark` | supported AMD / CPU conversion | compatible runtime loading; verify model/scheme support |
| `KerasTensorFlowConverter` / `keras-savedmodel` | Keras MobileNetV2 ImageNet | keras | `models/mobilenet_v2.keras` → `artifacts/keras_saved_model` | CPU | TensorFlow SavedModel probabilities |
| `LiteRTModelOptimizer` / `litert-optimize` | Keras MobileNetV2 ImageNet | keras-savedmodel + keras calibration | `artifacts/keras_saved_model` → `artifacts/mobilenet_v2_int8.tflite` | CPU / mobile | quantized LiteRT accuracy; smoke calibration only |
| `MLXModelQuantizer` / `mlx-quantize` | Qwen2.5-1.5B-Instruct | hf-mlx | `artifacts/qwen-mlx-fp` → `artifacts/qwen-mlx-q4` | Apple Silicon | MLX generation and memory |
| `ONNXOpenVINOConverter` / `onnx-openvino` | Glassbox YOLO11n | glassbox | `models/yolo11n.onnx` → `artifacts/yolo11n_ir` | Intel / CPU | OpenVINO raw tensor parity |
| `ONNXModelOptimizer` / `onnx-optimize` | Glassbox YOLO11n | glassbox | `models/yolo11n.onnx` → `artifacts/yolo11n_optimized.onnx` | CPU | CPU ONNX Runtime raw tensor parity |
| `ONNXORTConverter` / `onnx-ort` | Glassbox YOLO11n | glassbox | `models/yolo11n.onnx` → `artifacts/yolo11n_ort` | CPU / mobile | ORT-format raw tensor parity |
| `ONNXModelQuantizer` / `onnx-quantize` | DistilBERT SST-2 | distilbert-inputs | `models/distilbert.onnx` → `artifacts/distilbert_int8.onnx` | CPU | ONNX Runtime logits and predicted label |
| `ONNXModelAutoCaster` / `onnx-autocast` | Glassbox YOLO11n | glassbox | `models/yolo11n.onnx` → `models/yolo11n_fp16.onnx` | CPU preparation / CUDA deployment | FP16 TensorRT packet detection agreement |
| `ONNXModelOptQuantizer` / `onnx-modelopt-quantize` | Glassbox YOLO11n | glassbox + separate calibration images | `models/yolo11n.onnx` → `models/yolo11n_int8.onnx` | CPU calibration / CUDA deployment | INT8 TensorRT packet detection agreement |
| `ONNXTRTConverter` / `onnx-tensorrt` | Glassbox YOLO11n | glassbox | `models/yolo11n.onnx` → `artifacts/yolo11n.engine` | CUDA | native TensorRT raw tensor vs CPU ONNX reference |
| `TensorFlowLiteRTConverter` / `tensorflow-litert` | Keras MobileNetV2 ImageNet | keras-savedmodel | `artifacts/keras_saved_model` → `artifacts/mobilenet_v2_keras.tflite` | CPU / mobile | LiteRT probabilities; inspect signature |
| `TorchCoreAIConverter` / `torch-coreai` | MobileNetV2 (Torchvision ImageNet V2) | mobile | `models/mobilenet_v2.pt2` → `artifacts/mobilenet_v2.aimodel` | Apple Silicon / Core AI beta | Core AI logits |
| `TorchCoreMLConverter` / `torch-coreml` | MobileNetV2 (Torchvision ImageNet V2) | mobile | `models/mobilenet_v2.pt2` → `artifacts/mobilenet_v2.mlpackage` | macOS validation | Core ML logits |
| `TorchExecuTorchConverter` / `torch-executorch` | MobileNetV2 (Torchvision ImageNet V2) | mobile | `models/mobilenet_v2.pt2` → `artifacts/mobilenet_v2.pte` | CPU / mobile XNNPACK | ExecuTorch logits |
| `TorchLiteRTConverter` / `torch-litert` | MobileNetV2 (Torchvision ImageNet V2) | mobile | `models/mobilenet_v2.pt2` → `artifacts/mobilenet_v2_torch.tflite` | supported LiteRT host | LiteRT logits; inspect signature |
| `TorchONNXConverter` / `torch-onnx` | MobileNetV2 (Torchvision ImageNet V2) | mobile | `models/mobilenet_v2.pt2` → `artifacts/mobilenet_v2.onnx` | CPU / CUDA | ONNX Runtime logits |
| `TorchOpenVINOConverter` / `torch-openvino` | MobileNetV2 (Torchvision ImageNet V2) | mobile | `models/mobilenet_v2.pt2` → `artifacts/mobilenet_v2_ir` | Intel / CPU | OpenVINO logits |
| `TorchTRTConverter` / `torch-tensorrt` | MobileNetV2 (Torchvision ImageNet V2) | mobile --cuda | `models/mobilenet_v2_cuda.pt2` → `artifacts/mobilenet_v2_trt.pt2` | CUDA | torch.export.load + Torch-TensorRT runtime logits |

## Contents

- [Production and transformation Template fixtures](#production-and-transformation-template-fixtures)
- [Run model validation](#run-model-validation)

## Production and transformation Template fixtures

| Distribution | Template | Prepared artifact / payload | Acceptance gate |
|---|---|---|---|
| `sinapsis-vllm` | `vLLMBatchTextCompletion` | `models/qwen` | TextToLLMConversation → nonempty generation; batch/stream/multimodal as appropriate |
| `sinapsis-vllm` | `vLLMMultiModal` | `models/qwen-vl` | TextToLLMConversation → nonempty generation; batch/stream/multimodal as appropriate |
| `sinapsis-vllm` | `vLLMStreamingTextCompletion` | `models/qwen` | TextToLLMConversation → nonempty generation; batch/stream/multimodal as appropriate |
| `sinapsis-vllm` | `vLLMTextCompletion` | `models/qwen` | TextToLLMConversation → nonempty generation; batch/stream/multimodal as appropriate |
| `sinapsis-coreai` | `CoreAIImageInference` | `artifacts/mobilenet_v2.aimodel` | real packet inference vs NPZ reference; two packets and preserved unrelated modality |
| `sinapsis-coreai` | `CoreAIInference` | `artifacts/mobilenet_v2.aimodel` | real packet inference vs NPZ reference; two packets and preserved unrelated modality |
| `sinapsis-coreml` | `CoreMLImageInference` | `artifacts/mobilenet_v2.mlpackage` | real packet inference vs NPZ reference; two packets and preserved unrelated modality |
| `sinapsis-coreml` | `CoreMLInference` | `artifacts/mobilenet_v2.mlpackage` | real packet inference vs NPZ reference; two packets and preserved unrelated modality |
| `sinapsis-executorch` | `ExecuTorchImageInference` | `artifacts/mobilenet_v2.pte` | real packet inference vs NPZ reference; two packets and preserved unrelated modality |
| `sinapsis-executorch` | `ExecuTorchInference` | `artifacts/mobilenet_v2.pte` | real packet inference vs NPZ reference; two packets and preserved unrelated modality |
| `sinapsis-litert` | `LiteRTImageInference` | `artifacts/mobilenet_v2_keras.tflite` | real packet inference vs NPZ reference; two packets and preserved unrelated modality |
| `sinapsis-litert` | `LiteRTInference` | `artifacts/mobilenet_v2_keras.tflite` | real packet inference vs NPZ reference; two packets and preserved unrelated modality |
| `sinapsis-litert-lm` | `LiteRTLMStreamingTextGeneration` | `models/gemma.litertlm` | TextToLLMConversation → nonempty generation; batch/stream/multimodal as appropriate |
| `sinapsis-litert-lm` | `LiteRTLMTextGeneration` | `models/gemma.litertlm` | TextToLLMConversation → nonempty generation; batch/stream/multimodal as appropriate |
| `sinapsis-mlx` | `MLXStreamingTextGeneration` | `artifacts/qwen-mlx-fp` | TextToLLMConversation → nonempty generation; batch/stream/multimodal as appropriate |
| `sinapsis-mlx` | `MLXTextGeneration` | `artifacts/qwen-mlx-fp` | TextToLLMConversation → nonempty generation; batch/stream/multimodal as appropriate |
| `sinapsis-onnxruntime` | `ONNXRuntimeImageInference` | `models/yolo11n.onnx` | real packet inference vs NPZ reference; two packets and preserved unrelated modality |
| `sinapsis-onnxruntime` | `ONNXRuntimeInference` | `models/yolo11n.onnx` | real packet inference vs NPZ reference; two packets and preserved unrelated modality |
| `sinapsis-openvino` | `OpenVINOImageInference` | `artifacts/yolo11n_ir/model.xml` | real packet inference vs NPZ reference; two packets and preserved unrelated modality |
| `sinapsis-openvino` | `OpenVINOInference` | `artifacts/yolo11n_ir/model.xml` | real packet inference vs NPZ reference; two packets and preserved unrelated modality |
| `sinapsis-tensorrt` | `TensorRTImageInference` | `artifacts/yolo11n.engine` | real packet inference vs NPZ reference; two packets and preserved unrelated modality |
| `sinapsis-tensorrt` | `TensorRTInference` | `artifacts/yolo11n.engine` | real packet inference vs NPZ reference; two packets and preserved unrelated modality |
| `sinapsis-tensor-tools` | `DLPackToNumPy` | `Prepared MobileNet/YOLO image; synthetic numeric arrays for exact transform tests` | packet content, identity and representation; GPU DLPack gate for Torch consumer |
| `sinapsis-tensor-tools` | `DLPackToTorch` | `Prepared MobileNet/YOLO image; synthetic numeric arrays for exact transform tests` | packet content, identity and representation; GPU DLPack gate for Torch consumer |
| `sinapsis-tensor-tools` | `ImageResize` | `Prepared MobileNet/YOLO image; synthetic numeric arrays for exact transform tests` | packet content, identity and representation; GPU DLPack gate for Torch consumer |
| `sinapsis-tensor-tools` | `NumPyToTorch` | `Prepared MobileNet/YOLO image; synthetic numeric arrays for exact transform tests` | packet content, identity and representation; GPU DLPack gate for Torch consumer |
| `sinapsis-tensor-tools` | `TensorCast` | `Prepared MobileNet/YOLO image; synthetic numeric arrays for exact transform tests` | packet content, identity and representation; GPU DLPack gate for Torch consumer |
| `sinapsis-tensor-tools` | `TensorNormalize` | `Prepared MobileNet/YOLO image; synthetic numeric arrays for exact transform tests` | packet content, identity and representation; GPU DLPack gate for Torch consumer |
| `sinapsis-tensor-tools` | `TensorPermute` | `Prepared MobileNet/YOLO image; synthetic numeric arrays for exact transform tests` | packet content, identity and representation; GPU DLPack gate for Torch consumer |
| `sinapsis-tensor-tools` | `TensorReshape` | `Prepared MobileNet/YOLO image; synthetic numeric arrays for exact transform tests` | packet content, identity and representation; GPU DLPack gate for Torch consumer |
| `sinapsis-tensor-tools` | `TensorToDevice` | `Prepared MobileNet/YOLO image; synthetic numeric arrays for exact transform tests` | packet content, identity and representation; GPU DLPack gate for Torch consumer |
| `sinapsis-tensor-tools` | `TorchToNumPy` | `Prepared MobileNet/YOLO image; synthetic numeric arrays for exact transform tests` | packet content, identity and representation; GPU DLPack gate for Torch consumer |

## Run model validation

1. Prepare each model explicitly using `python -m sinapsis_framework_converter.testing.prepare_models KIND --root /absolute/fixtures` (vision fixtures require `--image`). The converter README lists dependencies per preparation kind. Keep the revision records, photo, reference arrays, hardware and package versions with your results. For llama.cpp pin a compatible native release/commit and provision the script and executable in `tools/llama.cpp`; no implicit native tool download.
2. Select one conversion at a time: `SINAPSIS_CONVERTER_TEST_ROUTE=ROUTE SINAPSIS_CONVERTER_FIXTURES=/absolute/fixtures SINAPSIS_TEST_KEEP_ARTIFACTS=1 python -m pytest tests/test_real_backends.py -k real_configured_backend -v` in the converter source directory with real Sinapsis and the corresponding extra installed.
3. Install the corresponding production runtime in a separate environment. The converter source test file `tests/test_deployment_pairs.py` can run without importing converter SDKs: `SINAPSIS_DEPLOYMENT_PAIR=ROUTE SINAPSIS_CONVERTER_FIXTURES=/absolute/fixtures python -m pytest tests/test_deployment_pairs.py -v`. It contains 17 numerical graph pairs, native Torch-TensorRT and Keras SavedModel checks, and two existing llama.cpp Template checks. Single-output runtime names may differ; the test only compares by sole output when exactly one is present. For multiple outputs use exact names. Explicit `SINAPSIS_TEST_INPUT_MAP` JSON can map renamed input ports. For LiteRT inspect the actual signature and choose `SINAPSIS_TEST_OPTIONS` when needed. Int8 I/O requires task-aware quantization/dequantization.
4. Run the production package's own packet/generation tests: `SINAPSIS_TEST_PACKAGE=sinapsis-tensorrt SINAPSIS_TEST_FIXTURES=/absolute/fixtures SINAPSIS_TEST_PREPROCESSING=1 python -m pytest tests/test_inference.py -k real_model_packets -v`. Change distribution to the corresponding runtime. For MLX, vLLM and LiteRT-LM use `tests/test_generation.py`; select `SINAPSIS_TEST_MODEL` for converted LLM artifacts. To isolate the vLLM text smoke test from VLM/batch/structured tests, use `-k 'text_completion and not batch'`.
5. TensorRT device ownership: install the matching `device-interop` extra and `sinapsis-tensor-tools[torch]` in the test environment only. Set `SINAPSIS_TEST_CUDA_INTEROP=1` and `SINAPSIS_TEST_FIXTURES=/absolute/fixtures`; run `tests/test_inference.py -k device_output_ownership_and_dlpack`. Test local GPU lifetime and real packet compatibility before enabling device output in production. Host output is the default.
6. Validate canonical Agent configurations with the real installed framework (`tests/test_configs.py` and `tests/test_framework.py`). Run the provided reader/preprocessing/generation examples from the fixture root using `sinx local jobs run`. Deep split/merge on device payloads remains a separate framework verification requirement.

Generative models and quantization schemes must be validated with a compatible runtime and model architecture. Use task-appropriate accuracy benchmarks in addition to artifact loading and numerical smoke tests.

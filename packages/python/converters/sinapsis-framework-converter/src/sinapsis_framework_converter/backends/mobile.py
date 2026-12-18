"""Keras, LiteRT and Core ML optimization routes."""
from pathlib import Path

from sinapsis_framework_converter.schemas import (
    KerasTensorFlowConverterArgs, TensorFlowLiteRTConverterArgs, LiteRTModelOptimizerArgs,
    CoreMLModelOptimizerArgs,
)


def keras_savedmodel(source: Path, output: Path, args: KerasTensorFlowConverterArgs) -> None:
    """Export a Keras v3 model without enabling unsafe custom deserialization."""
    import keras

    if source.suffix != '.keras':
        raise ValueError('Expected a trusted Keras v3 .keras artifact')
    model = keras.models.load_model(str(source), compile=False, safe_mode=True)
    model.export(str(output), format='tf_saved_model')


def tf_litert(source: Path, output: Path, args: TensorFlowLiteRTConverterArgs) -> None:
    """Convert a SavedModel using the current TensorFlow LiteRT conversion API."""
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_saved_model(str(source))
    if args.quantization != 'none':
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    if args.quantization == 'float16':
        converter.target_spec.supported_types = [tf.float16]
    output.write_bytes(converter.convert())


def litert_int8(source: Path, output: Path, args: LiteRTModelOptimizerArgs) -> None:
    """Perform calibrated INT8 conversion from a SavedModel using NPZ input batches."""
    import numpy as np
    import tensorflow as tf

    with np.load(args.calibration_data, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    if not arrays or any(a.ndim < 1 for a in arrays.values()):
        raise ValueError('Calibration NPZ must contain batched named input arrays')
    sizes = {a.shape[0] for a in arrays.values()}
    if len(sizes) != 1 or not next(iter(sizes)):
        raise ValueError('Calibration arrays must have the same nonzero batch count')

    def representative():
        for i in range(next(iter(sizes))):
            yield {name: data[i:i+1] for name, data in arrays.items()}

    converter = tf.lite.TFLiteConverter.from_saved_model(str(source))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    if args.integer_io:
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
    output.write_bytes(converter.convert())


def coreml_optimize(source: Path, output: Path, args: CoreMLModelOptimizerArgs) -> None:
    """Use Core ML Tools' maintained weight compression API."""
    import coremltools as ct
    from coremltools.optimize.coreml import OpLinearQuantizerConfig, OptimizationConfig, linear_quantize_weights

    model = ct.models.MLModel(str(source), skip_model_load=True)
    config = OptimizationConfig(global_config=OpLinearQuantizerConfig(mode='linear_symmetric', dtype=args.weight_dtype))
    linear_quantize_weights(model, config=config).save(str(output))

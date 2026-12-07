"""Keras ops input normalization for use inside model calls."""

import keras

from iseg.data_process.input_norm_types import InputNormTypes


def _cast_to_input_dtype(x, dtype):
    """Cast while preserving TensorFlow's unsigned integer wraparound."""

    dtype_name = str(dtype)

    if dtype_name.startswith("uint"):
        x = keras.ops.mod(keras.ops.trunc(x), 2 ** int(dtype_name[4:]))

    return keras.ops.cast(x, dtype=dtype)


def preprocess_zero_mean_unit_range(inputs):
    """Map image values from [0, 255] to [-1, 1]."""

    preprocessed_inputs = (2.0 / 255.0) * keras.ops.cast(inputs, "float32") - 1.0

    return _cast_to_input_dtype(preprocessed_inputs, inputs.dtype)


def keras_norm_preprocess(
    inputs,
    scale=False,
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
):

    x = keras.ops.cast(inputs, "float32")

    if scale:
        x = x / 255.0
        mean = [m / 255.0 for m in mean]
        std = [s / 255.0 for s in std]

    variance = [s ** 2 for s in std]
    mean = keras.ops.convert_to_tensor(mean, dtype=x.dtype)
    stddev = keras.ops.sqrt(keras.ops.convert_to_tensor(variance, dtype=x.dtype))
    stddev = keras.ops.maximum(stddev, keras.config.epsilon())

    x = (x - mean) / stddev

    return _cast_to_input_dtype(x, inputs.dtype)


def keras_norm_preprocess_invert(
    inputs,
    scale=False,
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
):

    x = keras.ops.cast(inputs, "float32")

    if scale:
        mean = [m / 255.0 for m in mean]
        std = [s / 255.0 for s in std]

    variance = [s ** 2 for s in std]
    mean = keras.ops.convert_to_tensor(mean, dtype=x.dtype)
    stddev = keras.ops.sqrt(keras.ops.convert_to_tensor(variance, dtype=x.dtype))
    stddev = keras.ops.maximum(stddev, keras.config.epsilon())

    x = mean + x * stddev

    if scale:
        x = x * 255.0

    return _cast_to_input_dtype(x, inputs.dtype)


def normalize_input_value_range(
    image,
    input_norm_type: InputNormTypes = InputNormTypes.ZERO_MEAN,
):

    if input_norm_type == InputNormTypes.NONE:
        return image
    elif input_norm_type == InputNormTypes.ZERO_MEAN:
        return preprocess_zero_mean_unit_range(image)
    elif input_norm_type == InputNormTypes.KERAS:
        return keras_norm_preprocess(image)
    elif input_norm_type == InputNormTypes.KERAS_SCALE:
        return keras_norm_preprocess(image, scale=True)
    else:
        raise ValueError(f"Unsupported input_norm_type: {input_norm_type}")


def invert_normalize_input_value_range(
    image,
    input_norm_type: InputNormTypes = InputNormTypes.ZERO_MEAN,
):
    if input_norm_type == InputNormTypes.NONE:
        return image
    elif input_norm_type == InputNormTypes.ZERO_MEAN:
        raise NotImplementedError("Not implemented")
    elif input_norm_type == InputNormTypes.KERAS:
        return keras_norm_preprocess_invert(image)
    elif input_norm_type == InputNormTypes.KERAS_SCALE:
        return keras_norm_preprocess_invert(image, scale=True)
    else:
        raise ValueError(f"Unsupported input_norm_type: {input_norm_type}")


def normalize_input_value_range_by_model(
    image,
    model,
):
    if not hasattr(model, "input_norm_type"):
        raise ValueError("model must have input_norm_type attribute")

    return normalize_input_value_range(image, input_norm_type=model.input_norm_type)

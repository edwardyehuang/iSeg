import jax
import keras

from iseg.utils.common import get_tensor_shape, get_tensor_rank


def dynamic_padding_2d(x, paddings, constant_values=0):
    if len(x.shape) != 4:
        raise ValueError(f"Expected NHWC input, received shape {x.shape}")
    if len(paddings) != 4:
        raise ValueError("paddings must contain top, bottom, left and right")

    top, bottom, left, right = (int(value) for value in paddings)
    if min(top, bottom, left, right) < 0:
        raise ValueError("paddings must be non-negative")
    return keras.ops.pad(
        x,
        ((0, 0), (top, bottom), (left, right), (0, 0)),
        constant_values=constant_values,
    )


def get_stable_float_dtype():
    return "bfloat16" if jax.default_backend() == "tpu" else "float32"


def get_stable_float_dtype_for_loss():
    return "float32"


def is_float(tensor):
    return keras.backend.is_float_dtype(tensor.dtype)

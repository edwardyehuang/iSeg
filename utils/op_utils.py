import jax
import keras


ENABLE_REPLACE_NAN_OR_INF = True


def _large_compatible_negative(tensor_type):
    if tensor_type == "float16":
        return -32768.0
    return -1e9


def safed_softmax(x, mask=None):
    dtype = x.dtype
    if mask is not None:
        mask_add = (1.0 - keras.ops.cast(mask, x.dtype))
        mask_add = mask_add * _large_compatible_negative(dtype)
        x = x + mask_add
    if dtype == "float16":
        x = keras.ops.cast(x, "float32")
        x = keras.ops.softmax(x, axis=-1)
        return keras.ops.cast(x, dtype)
    return keras.ops.softmax(x, axis=-1)


def replace_nan(x, value=0.0):
    return keras.ops.where(keras.ops.isnan(x), value, x)


def replace_inf(x):
    inf_to_zero = keras.ops.where(keras.ops.isinf(x), 0.0, x)
    max_value = keras.ops.max(inf_to_zero)
    min_value = keras.ops.min(inf_to_zero)
    return keras.ops.clip(x, min_value, max_value)


def replace_nan_or_inf(x, nan_value=0.0):
    if not ENABLE_REPLACE_NAN_OR_INF:
        return x
    return replace_inf(replace_nan(x, nan_value))


def guard_all(x, nan_value=0.0):
    return guard_grads(replace_nan_or_inf(x, nan_value), nan_value)


def guard_grads(x, nan_value=0.0):
    @jax.custom_vjp
    def guarded(value):
        return value

    guarded.defvjp(
        lambda value: (value, None),
        lambda _, upstream: (replace_nan_or_inf(upstream, nan_value),),
    )
    return guarded(x)


def l2_normalize(x, axis=-1, epsilon=1e-12):
    x = keras.ops.convert_to_tensor(x)
    if "complex" in x.dtype.name:
        square_real = keras.ops.square(keras.ops.real(x))
        square_imag = keras.ops.square(keras.ops.imag(x))
        square_sum = keras.ops.real(
            keras.ops.sum(square_real + square_imag, axis, keepdims=True)
        )
        x_inv_norm = keras.ops.rsqrt(keras.ops.maximum(square_sum, epsilon))
        norm_real = keras.ops.real(x) * x_inv_norm
        norm_imag = keras.ops.imag(x) * x_inv_norm
        return keras.ops.complex(norm_real, norm_imag)

    square_sum = keras.ops.sum(keras.ops.square(x), axis, keepdims=True)
    x_inv_norm = keras.ops.rsqrt(keras.ops.maximum(square_sum, epsilon))
    return x * x_inv_norm

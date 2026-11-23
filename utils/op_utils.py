import tensorflow as tf
import keras


ENABLE_REPLACE_NAN_OR_INF = True

def _large_compatible_negative(tensor_type):
    """Large negative number as Tensor.

    This function is necessary because the standard value for epsilon
    in this module (-1e9) cannot be represented using tf.float16

    Args:
        tensor_type: a dtype to determine the type.

    Returns:
        a large negative number.
    """
    # In case of dtype=float16 (e.g., for mixed-precision), the largest
    # negative number (dtypes.float16.min) is divided by 2, in order to
    # avoid overflows when summing negative inputs.
    if tensor_type == tf.float16:
        return tf.float16.min / 2.0
    return -1e9


def safed_softmax (x, mask=None):
    t = x.dtype

    if mask is not None:
        mask_add = (1.0 - tf.cast(mask, x.dtype)) * _large_compatible_negative(t)
        x += mask_add

    if t == tf.float16:
        x = tf.cast(x, tf.float32)
        x = tf.nn.softmax(x)
        x = tf.cast(x, t)
    else:
        x = tf.nn.softmax(x)

    return x



def replace_nan(x, value=0.0):
    return tf.where(tf.math.is_nan(x), tf.ones_like(x) * value, x)


def replace_inf(x):

    inf_to_zero = tf.where(tf.math.is_inf(x), tf.zeros_like(x), x)
    max_value = tf.reduce_max(inf_to_zero)
    min_value = tf.reduce_min(inf_to_zero)

    return tf.clip_by_value(x, min_value, max_value)


def replace_nan_or_inf(x, nan_value=0.0):
    if not ENABLE_REPLACE_NAN_OR_INF:
        return x

    with tf.name_scope("replace_nan_or_inf"):
        return replace_inf(replace_nan(x, nan_value))


def guard_all(x, nan_value=0.0):

    x = replace_nan_or_inf(x, nan_value=nan_value)
    x = guard_grads(x, nan_value=nan_value)

    return x


def guard_grads (x, nan_value=0.0):
    @tf.custom_gradient
    def guard_grads_func (x):

        def grad (upstream):

            return replace_nan_or_inf(upstream, nan_value=nan_value)
        
        return x, grad
    
    return guard_grads_func(x)


def l2_normalize(x, axis=-1, epsilon=1e-12):

    x = keras.ops.convert_to_tensor(x)
    if "complex" in x.dtype.name:
        square_real = keras.ops.square(keras.ops.real(x))
        square_imag = keras.ops.square(keras.ops.imag(x))
        square_sum = keras.ops.real(
            keras.ops.sum(square_real + square_imag, axis, keepdims=True))
        x_inv_norm = keras.ops.rsqrt(keras.ops.maximum(square_sum, epsilon))
        norm_real = keras.ops.multiply(keras.ops.real(x), x_inv_norm)
        norm_imag = keras.ops.multiply(keras.ops.imag(x), x_inv_norm)
        return keras.ops.complex(norm_real, norm_imag)

    square_sum = keras.ops.sum(keras.ops.square(x), axis, keepdims=True)
    x_inv_norm = keras.ops.rsqrt(keras.ops.maximum(square_sum, epsilon))

    return keras.ops.multiply(x, x_inv_norm)
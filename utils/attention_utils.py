# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras


def flatten_hw(inputs):
    return keras.ops.reshape(
        inputs,
        (inputs.shape[0], inputs.shape[1] * inputs.shape[2], inputs.shape[-1]),
    )


def transpose_hw_c(x):
    return keras.ops.transpose(x, (0, 2, 1))


def get_attention(query, key, apply_scale=False, numeric_stable=False):
    x_dtype = query.dtype
    if numeric_stable:
        query = keras.ops.cast(query, "float32")
        key = keras.ops.cast(key, "float32")

    x = keras.ops.matmul(query, key)
    if apply_scale:
        x = x / keras.ops.sqrt(keras.ops.cast(query.shape[-1], x.dtype))
    x = keras.ops.softmax(x, axis=-1)
    if numeric_stable:
        x = keras.ops.cast(x, x_dtype)
    return x


def compute_2d_self_attention(query, key, scale=False):
    query = flatten_hw(query)
    key = transpose_hw_c(flatten_hw(key))
    attention_map = keras.ops.matmul(query, key)
    if scale:
        attention_map = attention_map / keras.ops.sqrt(
            keras.ops.cast(query.shape[-1], attention_map.dtype)
        )
    return keras.ops.softmax(attention_map, axis=-1)


def get_axial_attention(query, key, axis=1, apply_scale=False):
    if axis == 1:
        query = keras.ops.transpose(query, (0, 2, 1, 3))
        key = keras.ops.transpose(key, (0, 2, 3, 1))
    elif axis == 2:
        key = keras.ops.transpose(key, (0, 1, 3, 2))
    else:
        raise ValueError("axis must be 1 or 2")
    return get_attention(query, key, apply_scale=apply_scale)

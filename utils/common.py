# ====================================================================
# MIT License
# Copyright (c) 2024 edwardyehuang (https://github.com/edwardyehuang)
# ====================================================================

import math
import numbers
import os
import random

import jax
import keras
import numpy as np


DEFAULT_IMAGE_RESIZE_METHOD = "bilinear"
DEFAULT_ALIGN_CORNERS = False


def set_random_seed(seed=0):
    print(f'Use the random seed "{seed}"')
    keras.utils.set_random_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def enable_mixed_precision(use_tpu=False):
    if use_tpu:
        keras.mixed_precision.set_global_policy("mixed_bfloat16")
        return

    devices = jax.devices("gpu")
    support_bfloat16 = bool(devices)
    for device in devices:
        capability = getattr(device, "compute_capability", None)
        device_kind = getattr(device, "device_kind", "")
        if capability is None:
            support_bfloat16 = False
            continue
        major = int(str(capability).split(".")[0])
        support_bfloat16 &= major >= 8
        support_bfloat16 &= "A800" not in device_kind
        support_bfloat16 &= "L20" not in device_kind

    policy = "mixed_bfloat16" if support_bfloat16 else "mixed_float16"
    keras.mixed_precision.set_global_policy(policy)


def get_tensor_shape(x, return_list=False):
    shapes = list(x.shape)
    if any(shape is None for shape in shapes):
        dynamic_shapes = keras.ops.shape(x)
        for i, shape in enumerate(shapes):
            if shape is None:
                shapes[i] = dynamic_shapes[i]
    if return_list:
        return shapes
    return tuple(shapes)


def get_tensor_rank(x):
    return len(get_tensor_shape(x, return_list=True))


def isinstance_all(inputs, t):
    return all(isinstance(x, t) for x in inputs)


def smart_where(cond, x, y, name=None):
    del name
    if isinstance(cond, bool):
        return x if cond else y
    return keras.ops.where(cond, x, y)


def _resize_align_corners(images, size, method):
    input_height = int(images.shape[-3])
    input_width = int(images.shape[-2])
    output_height = int(size[0])
    output_width = int(size[1])
    if input_height <= 1 or input_width <= 1:
        raise ValueError("align_corners resize requires spatial dimensions greater than 1")

    scale_h = (output_height - 1) / (input_height - 1)
    scale_w = (output_width - 1) / (input_width - 1)
    output_shape = list(images.shape)
    output_shape[-3] = output_height
    output_shape[-2] = output_width
    jax_method = {"bilinear": "linear", "bicubic": "cubic"}.get(method, method)
    return jax.image.scale_and_translate(
        images,
        output_shape,
        spatial_dims=(-3, -2),
        scale=jax.numpy.asarray([scale_h, scale_w]),
        translation=jax.numpy.asarray(
            [0.5 * (1 - scale_h), 0.5 * (1 - scale_w)]
        ),
        method=jax_method,
        antialias=False,
    )


def resize_image(images, size, method=None, name=None, antialias=False):
    del name
    if method is None:
        method = DEFAULT_IMAGE_RESIZE_METHOD
    method = str(method).lower()
    if method.endswith("nearest_neighbor"):
        method = "nearest"
    elif method.endswith("bilinear"):
        method = "bilinear"
    elif method.endswith("bicubic"):
        method = "bicubic"
    if method not in ("bilinear", "nearest", "bicubic"):
        raise ValueError(f"Unsupported resize method: {method}")

    size = (int(size[0]), int(size[1]))
    if DEFAULT_ALIGN_CORNERS:
        result = _resize_align_corners(images, size, method)
    else:
        result = keras.ops.image.resize(
            images, size=size, interpolation=method, antialias=antialias
        )
    return keras.ops.cast(result, images.dtype)


def get_scaled_size_v2(size, scale_rate=1.0):
    size_h = size[0]
    size_w = size[1]
    pad_h = size_h % 2
    pad_w = size_w % 2
    size_h -= pad_h
    size_w -= pad_w

    if isinstance_all([size_h, size_w], int) and isinstance(
        scale_rate, numbers.Real
    ):
        return [int(scale_rate * size_h) + pad_h, int(scale_rate * size_w) + pad_w]

    target_size_h = keras.ops.cast(
        scale_rate * keras.ops.cast(size_h, "float32"), "int32"
    )
    target_size_w = keras.ops.cast(
        scale_rate * keras.ops.cast(size_w, "float32"), "int32"
    )
    return [target_size_h + pad_h, target_size_w + pad_w]


def get_scaled_size(inputs, scale_rate, pad_mode=0):
    inputs_size = get_tensor_shape(inputs, return_list=True)[1:3]
    if pad_mode == 0:
        return get_scaled_size_v2(inputs_size, scale_rate)
    if pad_mode != 1:
        raise ValueError(f"Not supported pad_mode = {pad_mode}")

    inputs_size_h = inputs_size[0]
    inputs_size_w = inputs_size[1]
    if isinstance_all([inputs_size_h, inputs_size_w], int) and isinstance(
        scale_rate, numbers.Real
    ):
        target_size_h = int(scale_rate * inputs_size_h)
        target_size_w = int(scale_rate * inputs_size_w)
        if target_size_h % 2 == 0 and inputs_size_h % 2 != 0:
            target_size_h += 1
        if target_size_w % 2 == 0 and inputs_size_w % 2 != 0:
            target_size_w += 1
        return [target_size_h, target_size_w]

    target_size_h = keras.ops.cast(
        scale_rate * keras.ops.cast(inputs_size_h, "float32"), "int32"
    )
    target_size_w = keras.ops.cast(
        scale_rate * keras.ops.cast(inputs_size_w, "float32"), "int32"
    )
    target_size_h = smart_where(
        (target_size_h % 2 == 0) & (inputs_size_h % 2 != 0),
        target_size_h + 1,
        target_size_h,
    )
    target_size_w = smart_where(
        (target_size_w % 2 == 0) & (inputs_size_w % 2 != 0),
        target_size_w + 1,
        target_size_w,
    )
    return [target_size_h, target_size_w]


def down_size_image_by_scale(images, scale, method=None, name=None):
    image_height = int(images.shape[-3])
    image_width = int(images.shape[-2])
    target_height = (image_height + scale - 1) // scale
    target_width = (image_width + scale - 1) // scale
    return resize_image(images, (target_height, target_width), method, name)


def resample_absolute_position_embedding(
    position_embedding,
    target_size,
    source_size=None,
    num_prefix_tokens=1,
    method="bicubic",
    antialias=False,
):
    batch_size, num_pos_tokens, channels = get_tensor_shape(position_embedding)
    num_new_tokens = target_size[0] * target_size[1] + num_prefix_tokens

    if num_prefix_tokens:
        num_spatial_pos_tokens = num_pos_tokens - num_prefix_tokens
        spatial_pos_embedding = position_embedding[:, num_prefix_tokens:]
        prefix_pos_embedding = position_embedding[:, :num_prefix_tokens]
    else:
        num_spatial_pos_tokens = num_pos_tokens
        spatial_pos_embedding = position_embedding
        prefix_pos_embedding = None

    if source_size is None:
        hw = int(math.sqrt(num_spatial_pos_tokens))
        if hw * hw != num_spatial_pos_tokens:
            raise ValueError("source_size is required for a non-square token grid")
        source_size = (hw, hw)

    original_dtype = position_embedding.dtype
    spatial_pos_embedding = keras.ops.reshape(
        spatial_pos_embedding,
        (batch_size, source_size[0], source_size[1], channels),
    )
    spatial_pos_embedding = keras.ops.image.resize(
        spatial_pos_embedding,
        size=target_size,
        interpolation=method,
        antialias=antialias,
    )
    output_embedding = keras.ops.reshape(
        spatial_pos_embedding, (batch_size, -1, channels)
    )
    output_embedding = keras.ops.cast(output_embedding, original_dtype)

    if prefix_pos_embedding is not None:
        output_embedding = keras.ops.concatenate(
            [prefix_pos_embedding, output_embedding], axis=1
        )
    if output_embedding.shape[1] != num_new_tokens:
        raise ValueError("Position embedding token count mismatch")
    return output_embedding

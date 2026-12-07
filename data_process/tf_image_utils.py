"""TensorFlow image utilities for tf.data input pipelines."""

import tensorflow as tf


DEFAULT_IMAGE_RESIZE_METHOD = "bilinear"
DEFAULT_ALIGN_CORNERS = False


def get_tensor_shape(x, return_list=False):
    shapes = list(x.shape)
    dynamic_shapes = tf.shape(x)

    for i, shape in enumerate(shapes):
        if shape is None:
            shapes[i] = dynamic_shapes[i]

    if return_list:
        return shapes
    return tuple(shapes)


def isinstance_all(inputs, t):
    return all(isinstance(x, t) for x in inputs)


def smart_where(cond, x, y, name=None):
    if name is None:
        name = "smart_where"

    if isinstance(cond, bool):
        return x if cond else y

    return tf.where(cond, x, y, name=name)


def resize_image(images, size, method=None, name=None, antialias=False):
    if method is None:
        method = DEFAULT_IMAGE_RESIZE_METHOD

    if isinstance(method, str):
        method = method.lower()

    if method == "bilinear" or method == tf.image.ResizeMethod.BILINEAR:
        method = tf.image.ResizeMethod.BILINEAR
    elif method == "nearest" or method == tf.image.ResizeMethod.NEAREST_NEIGHBOR:
        method = tf.image.ResizeMethod.NEAREST_NEIGHBOR
    elif method == "bicubic" or method == tf.image.ResizeMethod.BICUBIC:
        method = tf.image.ResizeMethod.BICUBIC
    else:
        raise ValueError(f"Unsupported resize method: {method}")

    if DEFAULT_ALIGN_CORNERS:
        x = tf.compat.v1.image.resize(
            images,
            size,
            method=method,
            align_corners=True,
            name=name,
        )
    else:
        x = tf.image.resize(
            images,
            size,
            method=method,
            antialias=antialias,
            name=name,
        )

    return tf.cast(x, images.dtype)


def get_scaled_size_v2(size, scale_rate=1.0):
    size_h = size[0]
    size_w = size[1]

    pad_h = tf.math.floormod(size_h, 2)
    pad_w = tf.math.floormod(size_w, 2)

    size_h -= pad_h
    size_w -= pad_w

    target_size_h = tf.cast(scale_rate * tf.cast(size_h, tf.float32), tf.int32)
    target_size_w = tf.cast(scale_rate * tf.cast(size_w, tf.float32), tf.int32)

    return [target_size_h + pad_h, target_size_w + pad_w]


def get_scaled_size(inputs, scale_rate, pad_mode=0):
    inputs_size = get_tensor_shape(inputs, return_list=True)[1:3]

    if pad_mode == 0:
        return get_scaled_size_v2(inputs_size, scale_rate)
    elif pad_mode == 1:
        pad_size = 1
    else:
        raise ValueError(f"Not supported pad_mode = {pad_mode}")

    inputs_size_h = inputs_size[0]
    inputs_size_w = inputs_size[1]

    if isinstance_all([inputs_size_h, inputs_size_w, scale_rate], int):
        target_size_h = int(scale_rate * inputs_size_h)
        target_size_w = int(scale_rate * inputs_size_w)
    else:
        target_size_h = tf.cast(scale_rate * tf.cast(inputs_size_h, tf.float32), tf.int32)
        target_size_w = tf.cast(scale_rate * tf.cast(inputs_size_w, tf.float32), tf.int32)

    cond_h = (target_size_h % 2 == 0) & (inputs_size_h % 2 != 0)
    cond_w = (target_size_w % 2 == 0) & (inputs_size_w % 2 != 0)

    target_size_h = smart_where(cond_h, target_size_h + pad_size, target_size_h)
    target_size_w = smart_where(cond_w, target_size_w + pad_size, target_size_w)

    return [target_size_h, target_size_w]

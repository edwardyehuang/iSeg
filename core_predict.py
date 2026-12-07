# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import math
import os

import keras
import numpy as np
import tensorflow as tf

from iseg.data_process.utils import pad_to_bounding_box
from iseg.data_process.input_norm_types import InputNormTypes
from iseg.data_process.input_norm import normalize_input_value_range
from iseg.data_process.mean_pixel import get_mean_pixel
from iseg.core_inference import (
    convert_to_list_if_dict,
    convert_to_list_if_single,
    multi_results_handler,
)
from iseg.core_model import SegBase
from iseg.utils.data_loader import load_image_tensor_from_path


def predict_with_dir(
    distribute_strategy,
    batch_size: int,
    model,
    input_dir: str,
    crop_height=512,
    crop_width=512,
    resize_height=None,
    resize_width=None,
    image_sets=None,
    scale_rates=[0.5, 0.75, 1.0, 1.25, 1.5, 1.75],
    flip=True,
    output_dir=None,
    image_predict_func=None,
    output_ext=".png",
):
    if image_predict_func is None:
        image_predict_func = default_image_predict
    output_dir = output_dir or input_dir
    tf.io.gfile.makedirs(output_dir)

    print("Input dir : ", input_dir)
    print("Output dir : ", output_dir)
    if not os.path.isdir(input_dir):
        raise ValueError(f"Input directory {input_dir} does not exist")

    paths, names = get_data_paths(input_dir, image_sets)
    image_count = len(paths)
    if image_count == 0:
        raise ValueError("No images found in the input directory")

    current_dtype = keras.backend.floatx()
    ds = tf.data.Dataset.from_tensor_slices((paths, names))
    ds = ds.map(
        data_process(
            crop_height,
            crop_width,
            resize_height=resize_height,
            resize_width=resize_width,
            input_norm_type=model.input_norm_type,
            dtype=current_dtype,
        ),
        num_parallel_calls=tf.data.experimental.AUTOTUNE,
    )
    num_takes = int(math.ceil(image_count / batch_size) * batch_size)
    ds = ds.repeat().take(num_takes)
    ds = ds.batch(batch_size, drop_remainder=True)
    ds = ds.prefetch(tf.data.experimental.AUTOTUNE)

    model.inference_configs.scale_rates = scale_rates
    model.inference_configs.flip = flip
    model.inference_configs.use_cpu_cache = False

    for image_tensor, output_size, output_name in ds:
        if image_predict_func is default_image_predict:
            with distribute_strategy.scope():
                logits = model.predict(
                    image_tensor,
                    batch_size=batch_size,
                    verbose=0,
                )
            predicts = _prediction_outputs(logits)
        else:
            predicts = image_predict_func(
                model,
                keras.ops.cast(image_tensor, current_dtype),
                scale_rates,
                flip,
            )

        output_size = np.asarray(output_size)
        output_name = np.asarray(output_name)
        for i, batch_predict in enumerate(predicts):
            batch_predict = np.asarray(batch_predict)
            for k in range(batch_size):
                height, width = map(int, output_size[k])
                predict = batch_predict[k, :height, :width]
                predict = np.asarray(predict, dtype=np.uint8)
                png = tf.io.encode_png(predict)
                name = output_name[k]
                if isinstance(name, bytes):
                    name = name.decode("utf-8")
                if i > 0:
                    name = f"{name}_{i}"
                path = os.path.join(output_dir, name + output_ext)
                tf.io.write_file(path, png)
        yield batch_size


def _prediction_outputs(logits):
    logits = convert_to_list_if_dict(logits)
    logits = convert_to_list_if_single(logits)
    predicts = multi_results_handler(
        logits,
        lambda x: keras.ops.cast(keras.ops.argmax(x, axis=-1), "int32"),
    )
    return multi_results_handler(
        predicts, lambda x: keras.ops.expand_dims(x, axis=-1)
    )


def get_data_paths(input_dir, image_sets=None):
    paths = []
    names = []
    for root, dirs, files in tf.io.gfile.walk(input_dir):
        for filename in files:
            file_path = root + os.sep + filename
            filename_wo_ext = os.path.splitext(filename)[0]
            if image_sets is not None and filename_wo_ext not in image_sets:
                continue
            paths.append(file_path)
            names.append(filename_wo_ext)
    return paths, names


def data_process(
    crop_height,
    crop_width,
    resize_height=None,
    resize_width=None,
    input_norm_type=InputNormTypes.ZERO_MEAN,
    dtype=tf.float32,
):
    dtype = tf.as_dtype(dtype)

    def inner_fn(file_path, filename_wo_ext):
        image_tensor, _ = load_image_tensor_from_path(file_path)
        if resize_height is not None and resize_width is not None:
            image_tensor = tf.image.resize(
                image_tensor,
                [resize_height, resize_width],
                method=tf.image.ResizeMethod.BILINEAR,
            )
        image_size = tf.shape(image_tensor)[0:2]
        image_tensor = pad_to_bounding_box(
            image_tensor,
            0,
            0,
            crop_height,
            crop_width,
            pad_value=get_mean_pixel(input_norm_type),
        )
        image_tensor = tf.cast(image_tensor, dtype)
        return image_tensor, image_size, filename_wo_ext

    return inner_fn


def default_image_predict(
    model: SegBase,
    image_tensor,
    scale_rates=[0.5, 0.75, 1.0, 1.25, 1.5, 1.75],
    flip=True,
):
    logits = model.inference_with_multi_scales(
        image_tensor,
        training=False,
        scale_rates=scale_rates,
        flip=flip,
    )
    return _prediction_outputs(logits)

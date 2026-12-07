# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import jax
import keras
import numpy as np

from iseg.utils.sliding_window_inference_utils import get_sliding_start_indexs


def internel_inference(inputs, model, training=None, call_fn=None):
    if call_fn is not None:
        return call_fn(inputs, training=training)
    return model(inputs, training=training)


def inference_fn(
    inputs,
    model,
    num_class=21,
    training=False,
    sliding_window_crop_size=None,
    call_fn=None,
):
    del num_class
    if sliding_window_crop_size is None:
        model_results = internel_inference(
            inputs, model, training=training, call_fn=call_fn
        )
    else:
        model_results = inference_with_sliding_window(
            inputs,
            model=model,
            training=training,
            windows_size=sliding_window_crop_size,
            call_fn=call_fn,
        )
    return _discard_aux_outputs(model_results, model)


def _discard_aux_outputs(model_results, model):
    if not model.discard_aux_outputs_during_inference:
        return model_results

    num_aux_loss = model.num_aux_loss
    if num_aux_loss <= 0 or isinstance(model_results, dict):
        return model_results

    results_list = convert_to_list_if_single(model_results)
    num_main_outputs = len(results_list) - num_aux_loss
    if num_main_outputs <= 0:
        return model_results
    return free_from_list_if_single(results_list[:num_main_outputs])


def check_if_tuple_or_list(inputs):
    return isinstance(inputs, (list, tuple))


def convert_to_list_if_single(inputs):
    if not check_if_tuple_or_list(inputs):
        return [inputs]
    return inputs


def convert_to_list_if_dict(inputs):
    if isinstance(inputs, dict):
        return list(inputs.values())
    return inputs


def free_from_list_if_single(inputs):
    if not check_if_tuple_or_list(inputs):
        raise ValueError("Inputs already single")
    if len(inputs) == 1:
        return inputs[0]
    return inputs


def get_first_tensor(inputs):
    inputs = convert_to_list_if_dict(inputs)
    inputs = convert_to_list_if_single(inputs)
    return inputs[0]


def result_handler(inputs, seg_map_handler, others_handler=None):
    if len(inputs.shape) >= 3:
        return seg_map_handler(inputs)
    if others_handler is not None:
        return others_handler(inputs)
    return inputs


def multi_results_handler(multi_inputs, seg_map_handler, others_handler=None):
    return [
        result_handler(x, seg_map_handler, others_handler) for x in multi_inputs
    ]


def multi_results_add(v0, v1):
    return [a + b for a, b in zip(v0, v1)]


def _pad_2d(x, paddings, constant_values=0):
    top, bottom, left, right = map(int, paddings)
    pad_width = [(0, 0), (top, bottom), (left, right), (0, 0)]
    if isinstance(x, np.ndarray):
        return np.pad(x, pad_width, constant_values=constant_values)
    return keras.ops.pad(x, pad_width, constant_values=constant_values)


def create_base_tensor_for_cropped_result(tensor, full_size):
    def create(x):
        return keras.ops.zeros(
            (x.shape[0], full_size[0], full_size[1], x.shape[-1]), dtype=x.dtype
        )

    return multi_results_handler(
        tensor, create, lambda x: keras.ops.zeros_like(x)
    )


def get_sliding_window_slices_paddings_list(
    stride_h,
    stride_w,
    inputs_height,
    inputs_width,
):
    stride_h = int(stride_h)
    stride_w = int(stride_w)
    inputs_height = int(inputs_height)
    inputs_width = int(inputs_width)

    sliding_indexs_h = get_sliding_start_indexs(inputs_height, stride_h)
    sliding_indexs_w = get_sliding_start_indexs(inputs_width, stride_w)
    slices_list = []
    paddings_list = []
    inference_count_map = np.zeros(
        (1, inputs_height, inputs_width, 1), dtype=np.int32
    )

    for top in sliding_indexs_h:
        for left in sliding_indexs_w:
            bottom = top + stride_h
            right = left + stride_w
            paddings = (top, inputs_height - bottom, left, inputs_width - right)
            slices_list.append((top, bottom, left, right))
            paddings_list.append(paddings)
            cropped_once = np.ones((1, stride_h, stride_w, 1), dtype=np.int32)
            inference_count_map += _pad_2d(cropped_once, paddings)

    return slices_list, paddings_list, inference_count_map


def sliding_window_body(
    i, inputs, model, slices_list, training=False, call_fn=None
):
    top, bottom, left, right = slices_list[i]
    cropped_inputs = inputs[:, top:bottom, left:right, :]
    cropped_results = internel_inference(
        cropped_inputs, model, training=training, call_fn=call_fn
    )
    cropped_results = _discard_aux_outputs(cropped_results, model)
    if isinstance(cropped_results, dict):
        return cropped_results
    cropped_results = convert_to_list_if_dict(cropped_results)
    return convert_to_list_if_single(cropped_results)


def inference_with_sliding_window(
    inputs,
    model,
    training=False,
    windows_size=(769, 769),
    use_cpu_cache=True,
    call_fn=None,
):
    if windows_size is None:
        raise ValueError("Window size must not be None")

    inputs_height = int(inputs.shape[1])
    inputs_width = int(inputs.shape[2])
    stride_h = min(inputs_height, int(windows_size[0]))
    stride_w = min(inputs_width, int(windows_size[1]))
    slices_list, paddings_list, inference_count_map = (
        get_sliding_window_slices_paddings_list(
            stride_h, stride_w, inputs_height, inputs_width
        )
    )

    results = None
    output_keys = None
    for i, paddings in enumerate(paddings_list):
        cropped_results = sliding_window_body(
            i,
            inputs,
            model,
            slices_list,
            training=training,
            call_fn=call_fn,
        )
        if isinstance(cropped_results, dict):
            if output_keys is None:
                output_keys = list(cropped_results.keys())
            cropped_results = list(cropped_results.values())
        if use_cpu_cache:
            cropped_results = [
                np.asarray(jax.device_get(x)) for x in cropped_results
            ]
        cropped_results = multi_results_handler(
            cropped_results,
            seg_map_handler=lambda x: _pad_2d(x, paddings),
        )
        if results is None:
            results = cropped_results
        else:
            results = multi_results_add(results, cropped_results)

    if use_cpu_cache:
        results = [x / inference_count_map for x in results]
        results = [keras.ops.convert_to_tensor(x) for x in results]
    else:
        count_map = keras.ops.convert_to_tensor(inference_count_map)
        count_map = keras.ops.cast(count_map, results[0].dtype)
        results = [x / count_map for x in results]

    results = free_from_list_if_single(results)
    if output_keys is not None:
        if isinstance(results, list):
            return dict(zip(output_keys, results))
        return {output_keys[0]: results}
    return results

# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

from functools import partial

import h5py
import jax
import keras

from iseg.layers.stable_sync_bn import SyncBatchNormalization
from iseg.utils.hdf5_utils import (
    load_weights_from_hdf5_group,
    load_weights_from_hdf5_group_by_name,
    load_weights_from_hdf5_group_by_name_v2,
)


def get_all_layers(model, recursive=True, include_self=True):
    if not recursive:
        layers = list(getattr(model, "layers", []))
    else:
        layers = []
        for layer in getattr(model, "layers", []):
            layers.extend(get_all_layers(layer, recursive=True, include_self=True))
    if include_self:
        layers.append(model)
    return layers


def get_all_layers_v2(model, recursive=True, include_self=True):
    return get_all_layers(model, recursive=recursive, include_self=include_self)


def set_weight_decay(model, weight_decay=0.0001, decay_norm_vars=False):
    regularizer = keras.regularizers.L2(weight_decay)
    for layer in get_all_layers(model):
        if hasattr(layer, "kernel_regularizer"):
            layer.kernel_regularizer = regularizer
            if hasattr(layer, "kernel"):
                layer.kernel.regularizer = regularizer
        if hasattr(layer, "depthwise_regularizer"):
            layer.depthwise_regularizer = regularizer
        if decay_norm_vars:
            if hasattr(layer, "beta_regularizer"):
                layer.beta_regularizer = regularizer
            if hasattr(layer, "gamma_regularizer"):
                layer.gamma_regularizer = regularizer


def set_kernel_initializer(model, initializer):
    for layer in get_all_layers(model):
        if hasattr(layer, "kernel_initializer"):
            layer.kernel_initializer = initializer


def check_is_class_instance(obj, cls):
    cls = cls.func if isinstance(cls, partial) else cls
    return isinstance(obj, cls)


def set_bn_momentum(model, momentum=0.99):
    for layer in get_all_layers(model):
        if check_is_class_instance(
            layer, (keras.layers.BatchNormalization, SyncBatchNormalization)
        ):
            layer.momentum = momentum


def set_bn_epsilon(model, epsilon=1e-3):
    for layer in get_all_layers(model):
        if check_is_class_instance(
            layer, (keras.layers.BatchNormalization, SyncBatchNormalization)
        ):
            layer.epsilon = epsilon


def save_model_to_h5(model: keras.Model, path):
    model.save_weights(path)


def load_h5_weight(
    model,
    path,
    skip_mismatch=False,
    use_v2_behavior=False,
    by_name=True,
):
    if str(path).endswith((".weights.h5", ".weights.json", ".keras")):
        model.load_weights(path, skip_mismatch=skip_mismatch)
        return

    with h5py.File(path, "r", locking=False) as group:
        if "layer_names" not in group.attrs and "model_weights" in group:
            group = group["model_weights"]
        if by_name and use_v2_behavior:
            load_weights_from_hdf5_group_by_name_v2(
                group, model, skip_mismatch=skip_mismatch
            )
        elif by_name:
            load_weights_from_hdf5_group_by_name(
                group,
                get_all_layers(model),
                skip_mismatch=skip_mismatch,
            )
        else:
            load_weights_from_hdf5_group(
                group, model, skip_mismatch=skip_mismatch
            )


def get_training_value(training=None):
    if isinstance(training, int):
        return bool(training)
    return training


def repeat_fn(fn, elems, global_elems, name=None):
    del name

    def loop_fn(*gathered_elems):
        return fn(gathered_elems + global_elems)

    return jax.vmap(loop_fn)(*elems)


def multiply_with_sum(a, b, axis=0, name=None):
    del name
    b = keras.ops.cast(b, a.dtype)
    return keras.ops.sum(a * b, axis=axis)


def capture_func(model, func_name):
    captured_func = getattr(model, func_name, None)
    if captured_func is not None and callable(captured_func):
        return captured_func
    return None


class HookLayer(keras.Model):
    def __init__(self, target):
        super().__init__()
        self.target = target

    def call(self, inputs, training=None):
        return self.target(inputs, training=training)

import warnings

import ml_dtypes
import numpy as np

from iseg.utils.slash_utils import replace_slash


def load_attributes_from_hdf5_group(group, name):
    value = group.attrs[name]
    if isinstance(value, np.ndarray):
        return [item.decode("utf8") if hasattr(item, "decode") else item for item in value]
    if hasattr(value, "decode"):
        return value.decode("utf8")
    return value


def load_subset_weights_from_hdf5_group(group):
    weight_names = load_attributes_from_hdf5_group(group, "weight_names")
    return [np.asarray(group[weight_name]) for weight_name in weight_names]


def dtype_numpy(value):
    dtype = value.dtype
    if str(dtype) == "bfloat16":
        return np.dtype(ml_dtypes.bfloat16)
    return np.dtype(dtype)


def batch_set_value(tuples):
    for variable, value in tuples:
        variable.assign(np.asarray(value, dtype=dtype_numpy(variable)))


def is_weights_mismatch(symbolic_weight, weight_value):
    return _get_weight_shape(symbolic_weight) != weight_value.shape


def _get_weight_shape(weight):
    return tuple(weight.shape)


def _direct_model_weights(model):
    nested_weight_paths = {
        weight.path for layer in model.layers for weight in layer.weights
    }
    return [weight for weight in model.weights if weight.path not in nested_weight_paths]


def _assign_weight_values(
    layer,
    symbolic_weights,
    weight_values,
    skip_mismatch,
    description,
):
    if len(weight_values) != len(symbolic_weights):
        message = (
            f"Weight count mismatch for {description}: expected "
            f"{len(symbolic_weights)}, received {len(weight_values)}"
        )
        if skip_mismatch:
            warnings.warn(message, stacklevel=3)
            return []
        raise ValueError(message)

    assignments = []
    for symbolic_weight, weight_value in zip(symbolic_weights, weight_values):
        if is_weights_mismatch(symbolic_weight, weight_value):
            message = (
                f"Shape mismatch for {description}, weight {symbolic_weight.path}: "
                f"expected {_get_weight_shape(symbolic_weight)}, received {weight_value.shape}"
            )
            if skip_mismatch:
                warnings.warn(message, stacklevel=3)
                continue
            raise ValueError(message)
        assignments.append((symbolic_weight, weight_value))
    return assignments


def _load_top_level_weights(group, model, skip_mismatch):
    if "top_level_model_weights" not in group:
        return
    symbolic_weights = _direct_model_weights(model)
    weight_values = load_subset_weights_from_hdf5_group(
        group["top_level_model_weights"]
    )
    assignments = _assign_weight_values(
        model,
        symbolic_weights,
        weight_values,
        skip_mismatch,
        "top-level model",
    )
    batch_set_value(assignments)


def load_weights_from_hdf5_group_by_name(group, layers, skip_mismatch=False):
    layer_names = load_attributes_from_hdf5_group(group, "layer_names")
    index = {}
    for layer in layers:
        if layer.name:
            index.setdefault(replace_slash(layer.name), []).append(layer)

    assignments = []
    for index_in_file, name in enumerate(layer_names):
        weight_values = load_subset_weights_from_hdf5_group(group[name])
        for layer in index.get(replace_slash(name), []):
            assignments.extend(
                _assign_weight_values(
                    layer,
                    layer.weights,
                    weight_values,
                    skip_mismatch,
                    f"layer #{index_in_file} (named {layer.name})",
                )
            )
    batch_set_value(assignments)


def load_weights_from_hdf5_group_by_name_v2(group, model, skip_mismatch=False):
    load_weights_from_hdf5_group_by_name(
        group, model.layers, skip_mismatch=skip_mismatch
    )
    _load_top_level_weights(group, model, skip_mismatch)


def load_weights_from_hdf5_group(group, model, skip_mismatch=False):
    filtered_layers = [layer for layer in model.layers if layer.weights]
    layer_names = load_attributes_from_hdf5_group(group, "layer_names")
    filtered_layer_names = [
        name
        for name in layer_names
        if load_attributes_from_hdf5_group(group[name], "weight_names")
    ]
    if len(filtered_layer_names) != len(filtered_layers):
        raise ValueError(
            "Layer count mismatch when loading weights from file: "
            f"model expected {len(filtered_layers)}, found {len(filtered_layer_names)}"
        )

    assignments = []
    for index_in_file, (name, layer) in enumerate(
        zip(filtered_layer_names, filtered_layers)
    ):
        weight_values = load_subset_weights_from_hdf5_group(group[name])
        assignments.extend(
            _assign_weight_values(
                layer,
                layer.weights,
                weight_values,
                skip_mismatch,
                f"layer #{index_in_file} (named {layer.name})",
            )
        )
    batch_set_value(assignments)
    _load_top_level_weights(group, model, skip_mismatch)

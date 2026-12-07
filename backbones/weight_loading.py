import keras
import numpy as np


def _decode_names(names):
    return [name.decode("utf-8") if isinstance(name, bytes) else str(name) for name in names]


def _without_tf_suffix(name):
    return name[:-2] if name.endswith(":0") else name


def _dataset_names(group):
    names = []

    def collect(name, obj):
        import h5py

        if isinstance(obj, h5py.Dataset):
            names.append(name)

    group.visititems(collect)
    return set(names)


def _layer_group(file, layer):
    candidates = [layer.name]
    slash_name = layer.name.replace(".", "/")
    if slash_name != layer.name:
        candidates.append(slash_name)

    matches = [name for name in candidates if name in file]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous saved groups for layer {layer.name}: {matches}")
    return matches[0] if matches else None


def _child_name(parent, child):
    for separator in (".", "/"):
        prefix = parent.name + separator
        if child.name.startswith(prefix):
            return child.name[len(prefix) :]
    return child.name


def _variable_manifest(layer, prefix=""):
    child_layers = list(getattr(layer, "layers", []))
    child_variable_ids = {id(variable) for child in child_layers for variable in child.weights}
    own_variables = [variable for variable in layer.weights if id(variable) not in child_variable_ids]

    manifest = {}
    for variable in own_variables:
        variable_name = variable.name
        if isinstance(layer, keras.layers.DepthwiseConv2D) and variable_name == "kernel":
            variable_name = "depthwise_kernel"
        path = prefix + variable_name
        if path in manifest:
            raise ValueError(f"Duplicate backbone variable path {path}")
        manifest[path] = variable

    for child in child_layers:
        child_prefix = prefix + _child_name(layer, child) + "/"
        manifest.update(_variable_manifest(child, child_prefix))
    return manifest


def _saved_relative_name(group_name, weight_name):
    name = _without_tf_suffix(weight_name)
    for separator in ("/", "."):
        prefix = group_name + separator
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def _ordered_group_weights(group, group_name, layer):
    weight_names = _decode_names(group.attrs.get("weight_names", []))
    if set(weight_names) != _dataset_names(group):
        raise ValueError(f"Saved weight manifest does not match datasets for {layer.name}")

    variable_manifest = _variable_manifest(layer)
    expected_paths = set(variable_manifest)
    saved_manifest = {}
    for weight_name in weight_names:
        relative_name = _saved_relative_name(group_name, weight_name)
        normalized_name = relative_name.replace(".", "/")
        if relative_name not in expected_paths and normalized_name in expected_paths:
            relative_name = normalized_name
        saved_manifest[relative_name] = weight_name
    if len(saved_manifest) != len(weight_names):
        raise ValueError(f"Duplicate saved variable paths for {layer.name}")

    expected_paths = set(variable_manifest)
    saved_paths = set(saved_manifest)
    if expected_paths != saved_paths:
        missing = sorted(expected_paths - saved_paths)
        extra = sorted(saved_paths - expected_paths)
        raise ValueError(f"Weight paths mismatch for {layer.name}: missing={missing}, extra={extra}")

    for path, variable in variable_manifest.items():
        saved_shape = tuple(group[saved_manifest[path]].shape)
        if tuple(variable.shape) != saved_shape:
            raise ValueError(
                f"Weight shape mismatch for {variable.path}: "
                f"expected {tuple(variable.shape)}, received {saved_shape}"
            )

    path_by_variable_id = {id(variable): path for path, variable in variable_manifest.items()}
    if set(path_by_variable_id) != {id(variable) for variable in layer.weights}:
        raise ValueError(f"Could not construct a complete variable manifest for {layer.name}")
    return [saved_manifest[path_by_variable_id[id(variable)]] for variable in layer.weights]


def _validate_top_level_group(backbone, group, variables):
    weight_names = _decode_names(group.attrs.get("weight_names", []))
    if set(weight_names) != _dataset_names(group):
        raise ValueError("Saved weight manifest does not match top-level datasets")
    if len(weight_names) != len(variables):
        raise ValueError(
            f"Weight count mismatch for top-level weights: "
            f"expected {len(variables)}, received {len(weight_names)}"
        )

    saved_manifest = {_without_tf_suffix(name): name for name in weight_names}
    expected_names = {variable.name for variable in variables}
    if set(saved_manifest) != expected_names:
        raise ValueError("Top-level weight names do not exactly cover the backbone variables")

    position_embedding = getattr(backbone, "position_embedding", None)
    for variable in variables:
        weight_name = saved_manifest[variable.name]
        saved_shape = tuple(group[weight_name].shape)
        if variable is position_embedding and hasattr(backbone, "assign_position_embedding"):
            backbone.validate_position_embedding_shape(saved_shape)
        elif tuple(variable.shape) != saved_shape:
            raise ValueError(
                f"Weight shape mismatch for {variable.path}: "
                f"expected {tuple(variable.shape)}, received {saved_shape}"
            )

    return [saved_manifest[variable.name] for variable in variables]


def load_legacy_h5_weights(backbone, filepath):
    import h5py

    if not backbone.built:
        raise ValueError("Build the backbone with real inputs before loading weights")

    with h5py.File(filepath, "r", locking=False) as file:
        if "layer_names" not in file.attrs and "model_weights" in file:
            file = file["model_weights"]
        if "layer_names" not in file.attrs:
            raise ValueError(f"{filepath} is not a legacy Keras H5 weights file")

        saved_layer_names = _decode_names(file.attrs["layer_names"])
        layer_entries = []
        resolved_layer_names = []
        for layer in backbone.layers:
            group_name = _layer_group(file, layer)
            if group_name is None:
                raise ValueError(f"No saved weights group for layer {layer.name}")
            resolved_layer_names.append(group_name)
            group = file[group_name]
            weight_names = _ordered_group_weights(group, group_name, layer)
            layer_entries.append((layer, group, weight_names))

        if set(resolved_layer_names) != set(saved_layer_names) or len(resolved_layer_names) != len(saved_layer_names):
            missing = sorted(set(saved_layer_names) - set(resolved_layer_names))
            raise ValueError(f"Saved layers are not covered by the backbone: {missing}")

        child_variable_ids = {id(variable) for layer in backbone.layers for variable in layer.weights}
        top_level_variables = [variable for variable in backbone.weights if id(variable) not in child_variable_ids]
        top_level_group = file.get("top_level_model_weights")
        top_level_weight_names = []
        if top_level_group is not None:
            top_level_weight_names = _validate_top_level_group(
                backbone,
                top_level_group,
                top_level_variables,
            )
        elif top_level_variables:
            names = [variable.path for variable in top_level_variables]
            raise ValueError(f"No saved top-level weights for {names}")

        for layer, group, weight_names in layer_entries:
            values = [np.asarray(group[name]) for name in weight_names]
            layer.set_weights(values)

        if top_level_group is not None:
            position_embedding = getattr(backbone, "position_embedding", None)
            for variable, weight_name in zip(top_level_variables, top_level_weight_names):
                value = np.asarray(top_level_group[weight_name])
                if variable is position_embedding and hasattr(backbone, "assign_position_embedding"):
                    backbone.assign_position_embedding(value)
                else:
                    variable.assign(value)


def load_keras3_h5_weights(backbone, filepath):
    position_embedding = getattr(backbone, "position_embedding", None)
    if position_embedding is None or not hasattr(backbone, "assign_position_embedding"):
        backbone.load_weights(filepath)
        return

    try:
        backbone.load_weights(filepath)
    except ValueError as error:
        if position_embedding.path not in str(error):
            raise
        child_variable_ids = {
            id(variable) for layer in backbone.layers for variable in layer.weights
        }
        top_level_variables = [
            variable
            for variable in backbone.weights
            if id(variable) not in child_variable_ids
        ]
        position_index = next(
            index
            for index, variable in enumerate(top_level_variables)
            if variable is position_embedding
        )
        import h5py

        with h5py.File(filepath, "r", locking=False) as file:
            position_value = np.asarray(file["vars"][str(position_index)])
        backbone.validate_position_embedding_shape(position_value.shape)
        backbone.load_weights(filepath, skip_mismatch=True)
        backbone.assign_position_embedding(position_value)
        print(f"Resampled position embedding for {backbone.name} to {backbone.grid_size}")

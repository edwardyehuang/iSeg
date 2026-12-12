# ================================================================
# MIT License
# Copyright (c) 2026 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras


def resolve_mesh_shape(batch_size, num_devices):
    if num_devices <= 0:
        raise ValueError("At least one device is required")
    if batch_size <= 0:
        raise ValueError(f"Batch size must be positive, got {batch_size}")
    if batch_size >= num_devices:
        if batch_size % num_devices != 0:
            raise ValueError(
                f"Global batch size {batch_size} must be divisible by "
                f"device count {num_devices}"
            )
        data_replicas = num_devices
        model_shards = 1
    else:
        if num_devices % batch_size != 0:
            raise ValueError(
                f"Device count {num_devices} must be divisible by "
                f"global batch size {batch_size}"
            )
        data_replicas = batch_size
        model_shards = num_devices // batch_size
    samples_per_replica = batch_size // data_replicas
    return data_replicas, model_shards, samples_per_replica


def validate_batch_size_for_distribution(distribution, batch_size):
    data_replicas = distribution.num_model_replicas
    if batch_size <= 0:
        raise ValueError(f"Batch size must be positive, got {batch_size}")
    if batch_size % data_replicas != 0:
        raise ValueError(
            f"Global batch size {batch_size} must be divisible by "
            f"data replica count {data_replicas}"
        )
    return batch_size // data_replicas


def _should_shard_variable(variable, model_shards):
    if model_shards <= 1:
        return False
    path = variable.path.lower()
    if "depthwise" in path or "dwconv" in path:
        return False
    name = path.rsplit("/", 1)[-1]
    if name == "bias":
        rank = 1
    elif name == "kernel":
        rank = 2
    elif name == "embeddings":
        rank = 2
    else:
        return False
    shape = tuple(variable.shape)
    if len(shape) != rank or shape[-1] is None:
        return False
    return shape[-1] > 1 and shape[-1] % model_shards == 0


class HybridModelParallel(keras.distribution.ModelParallel):
    def get_variable_layout(self, variable):
        existing_layout = getattr(variable, "_layout", None)
        if existing_layout is not None:
            return existing_layout
        model_axis = self.device_mesh.axis_names.index("model")
        model_shards = self.device_mesh.shape[model_axis]
        axes = [None] * len(variable.shape)
        if _should_shard_variable(variable, model_shards):
            axes[-1] = "model"
        return keras.distribution.TensorLayout(axes, self.device_mesh)


def create_hybrid_distribution(batch_size, devices):
    devices = list(devices)
    data_replicas, model_shards, samples_per_replica = resolve_mesh_shape(
        batch_size, len(devices)
    )
    mesh = keras.distribution.DeviceMesh(
        shape=(data_replicas, model_shards),
        axis_names=("batch", "model"),
        devices=devices,
    )
    layout_map = keras.distribution.LayoutMap(device_mesh=mesh)
    distribution = HybridModelParallel(
        layout_map=layout_map,
        batch_dim_name="batch",
    )
    print(
        f"Hybrid mesh: global batch={batch_size}, devices={len(devices)}, "
        f"data replicas={data_replicas}, model shards={model_shards}, "
        f"samples per replica={samples_per_replica}"
    )
    return distribution

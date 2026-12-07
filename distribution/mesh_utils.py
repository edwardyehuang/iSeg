# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import jax
import keras

from iseg.distribution.distribution_utils import (
    get_compute_device_list,
    get_distribution_strategy,
)


def get_data_parallel_distribution(
    gpu_memory_growth=True,
    cuda_visible_devices=None,
    use_tpu=False,
    tpu_name=None,
    use_one_device_strategy=False,
):
    return get_distribution_strategy(
        gpu_memory_growth=gpu_memory_growth,
        cuda_visible_devices=cuda_visible_devices,
        use_tpu=use_tpu,
        tpu_name=tpu_name,
        use_one_device_strategy=use_one_device_strategy,
    )


def get_data_parallel_mesh(devices=None, batch_dim="batch"):
    if devices is None:
        devices = get_compute_device_list()
    if not devices:
        raise RuntimeError("No JAX devices found for data parallelism")
    return keras.distribution.DeviceMesh(
        shape=(len(devices),),
        axis_names=(batch_dim,),
        devices=devices,
    )


def get_data_parallel_layout_map(mesh, batch_dim="batch"):
    if isinstance(mesh, jax.sharding.Mesh):
        mesh = keras.distribution.DeviceMesh(
            shape=tuple(mesh.shape.values()),
            axis_names=mesh.axis_names,
            devices=mesh.devices,
        )
    if not isinstance(mesh, keras.distribution.DeviceMesh):
        raise TypeError("mesh must be a Keras DeviceMesh or a JAX Mesh")
    if batch_dim not in mesh.axis_names:
        raise ValueError(f"Mesh does not contain batch axis {batch_dim!r}")
    return keras.distribution.LayoutMap(device_mesh=mesh)

# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import os

import jax
import keras


def is_tpu_context():
    distribution = keras.distribution.distribution()
    if distribution is None:
        return False
    devices = distribution.device_mesh.devices
    return devices.size > 0 and all(
        device.platform == "tpu" for device in devices.flat
    )


def get_tpu_distribution():
    devices = jax.devices("tpu")
    if not devices:
        raise RuntimeError("No TPU devices are available to JAX")
    return keras.distribution.DataParallel(devices=devices)


def get_cpu_distribution():
    return keras.distribution.DataParallel(devices=jax.devices("cpu")[:1])


def build_one_device_distribution(device=None):
    if device is None:
        devices = get_compute_device_list()[:1]
    elif isinstance(device, (list, tuple)):
        if not device:
            raise ValueError("device must not be empty")
        devices = list(device[:1])
    else:
        devices = [device]
    return keras.distribution.DataParallel(devices=devices)


def build_data_parallel(dist_devices=None, auto_shard_dataset=True):
    if dist_devices is None:
        dist_devices = get_compute_device_list()
    return keras.distribution.DataParallel(
        devices=list(dist_devices),
        auto_shard_dataset=auto_shard_dataset,
    )


def get_distribution_strategy(
    gpu_memory_growth=True,
    cuda_visible_devices=None,
    use_tpu=False,
    tpu_name=None,
    use_one_device_strategy=False,
):
    del tpu_name
    if use_tpu:
        return get_tpu_distribution()

    dist_devices = _handle_cuda_visible_devices(cuda_visible_devices)
    if dist_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(dist_devices)
    set_gpu_memory_growth(gpu_memory_growth)

    if use_one_device_strategy:
        return build_one_device_distribution()
    return build_data_parallel()


def get_compute_device_list(use_tpu=False):
    if use_tpu:
        return list(jax.devices("tpu"))
    devices = list_gpus()
    return devices if devices else list(jax.devices("cpu"))


def list_gpus():
    return list(jax.devices("gpu"))


def set_gpu_memory_growth(growth=False):
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false" if growth else "true"


def get_gpu_counts():
    return len(list_gpus())


def all_reduce_values(values, reduce_op="sum", axis_name="batch"):
    if isinstance(reduce_op, str):
        reduce_op = reduce_op.lower()
    if reduce_op == "sum":
        return jax.lax.psum(values, axis_name=axis_name)
    if reduce_op == "mean":
        return jax.lax.pmean(values, axis_name=axis_name)
    if reduce_op == "max":
        return jax.lax.pmax(values, axis_name=axis_name)
    if reduce_op == "min":
        return jax.lax.pmin(values, axis_name=axis_name)
    raise ValueError(f"Unsupported collective reduction: {reduce_op}")


def _handle_cuda_visible_devices(cuda_visible_devices=None):
    if cuda_visible_devices is None:
        return None
    if isinstance(cuda_visible_devices, str):
        cuda_visible_devices = cuda_visible_devices.split(",")
    if isinstance(cuda_visible_devices, tuple):
        cuda_visible_devices = list(cuda_visible_devices)
    return [str(device).strip() for device in cuda_visible_devices]

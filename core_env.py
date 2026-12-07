# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import os

import jax
import keras
import tensorflow as tf


def _append_xla_flag(flag):
    flags = os.environ.get("XLA_FLAGS", "").split()
    if flag not in flags:
        flags.append(flag)
    os.environ["XLA_FLAGS"] = " ".join(flags)


def _enable_mixed_precision(use_tpu):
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
    print(f"Use {policy}")
    keras.mixed_precision.set_global_policy(policy)


def common_env_setup(
    run_eagerly=False,
    gpu_memory_growth=True,
    cuda_visible_devices=None,
    use_mesh=False,
    use_one_device_strategy=False,
    tpu_name=None,
    random_seed=0,
    mixed_precision=True,
    use_deterministic=True,
    num_op_parallelism_threads=-1,
    numpy_behavior=False,
    soft_device_placement=False,
):
    del use_mesh

    if numpy_behavior:
        raise ValueError("TensorFlow NumPy behavior is not supported by the JAX backend")
    if soft_device_placement:
        print("Device placement is managed by JAX sharding")

    if cuda_visible_devices is not None:
        if isinstance(cuda_visible_devices, (list, tuple)):
            cuda_visible_devices = ",".join(map(str, cuda_visible_devices))
        os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)

    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = (
        "false" if gpu_memory_growth else "true"
    )

    if use_deterministic:
        _append_xla_flag("--xla_gpu_deterministic_ops=true")
        tf.config.experimental.enable_op_determinism()

    if num_op_parallelism_threads is not None and num_op_parallelism_threads > 0:
        tf.config.threading.set_inter_op_parallelism_threads(
            num_op_parallelism_threads
        )
        tf.config.threading.set_intra_op_parallelism_threads(
            num_op_parallelism_threads
        )

    if run_eagerly:
        tf.data.experimental.enable_debug_mode()

    keras.utils.set_random_seed(random_seed)
    os.environ["PYTHONHASHSEED"] = str(random_seed)
    print(f'Use the random seed "{random_seed}"')
    print(f"use_deterministic = {use_deterministic}")

    use_tpu = tpu_name is not None
    if use_tpu:
        devices = jax.devices("tpu")
        if not devices:
            raise RuntimeError("No TPU devices are available to JAX")
    else:
        devices = jax.devices("gpu")
        if not devices:
            devices = jax.devices("cpu")

    if use_one_device_strategy:
        devices = devices[:1]

    distribution = keras.distribution.DataParallel(devices=devices)
    keras.distribution.set_distribution(distribution)
    print(f"JAX devices: {devices}")

    if mixed_precision:
        _enable_mixed_precision(use_tpu=use_tpu)

    return distribution


def common_env_clean(strategy):
    del strategy
    keras.distribution.set_distribution(None)

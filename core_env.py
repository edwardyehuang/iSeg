# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import os

import jax
import keras


def _append_xla_flag(flag):
    flags = os.environ.get("XLA_FLAGS", "").split()
    if flag not in flags:
        flags.append(flag)
    os.environ["XLA_FLAGS"] = " ".join(flags)


def _enable_mixed_precision(use_tpu, precision_dtype="auto"):
    if use_tpu:
        if precision_dtype not in ("auto", "bfloat16"):
            raise ValueError(
                "TPU mixed precision only supports bfloat16; "
                f"received {precision_dtype}"
            )
        keras.mixed_precision.set_global_policy("mixed_bfloat16")
        return

    if precision_dtype != "auto":
        policy = f"mixed_{precision_dtype}"
        print(f"Use {policy}")
        keras.mixed_precision.set_global_policy(policy)
        return

    devices = jax.devices("gpu")
    support_bfloat16 = bool(devices)
    for device in devices:
        capability = getattr(device, "compute_capability", None)
        if capability is None:
            support_bfloat16 = False
            continue
        major = int(str(capability).split(".")[0])
        support_bfloat16 &= major >= 8

    policy = "mixed_bfloat16" if support_bfloat16 else "mixed_float16"
    print(f"Use {policy}")
    keras.mixed_precision.set_global_policy(policy)


def common_env_setup(
    run_eagerly=False,
    gpu_memory_growth=True,
    cuda_visible_devices=None,
    use_one_device_strategy=False,
    batch_size=None,
    tpu_name=None,
    random_seed=0,
    mixed_precision=True,
    mixed_precision_dtype="auto",
    use_deterministic=True,
    num_op_parallelism_threads=-1,
    numpy_behavior=False,
    soft_device_placement=False,
):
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

    from iseg.data_process.utils import configure_tf_data_environment

    configure_tf_data_environment(
        use_deterministic=use_deterministic,
        run_eagerly=run_eagerly,
        num_op_parallelism_threads=num_op_parallelism_threads,
    )

    keras.utils.set_random_seed(random_seed)
    os.environ["PYTHONHASHSEED"] = str(random_seed)
    print(f'Use the random seed "{random_seed}"')
    print(f"use_deterministic = {use_deterministic}")

    use_tpu = tpu_name is not None
    if use_tpu:
        jax.distributed.initialize()
        devices = jax.devices("tpu")
        if not devices:
            raise RuntimeError("No TPU devices are available to JAX")
        print(
            f"JAX process {jax.process_index()}/{jax.process_count()}, "
            f"local devices: {jax.local_devices()}"
        )
    else:
        devices = jax.devices("gpu")
        if not devices:
            devices = jax.devices("cpu")

    if use_one_device_strategy:
        devices = devices[:1]

    from iseg.distribution.model_parallel import create_hybrid_distribution

    if batch_size is None:
        batch_size = len(devices)
    distribution = create_hybrid_distribution(batch_size, devices)
    keras.distribution.set_distribution(distribution)
    print(f"JAX devices: {devices}")

    if mixed_precision:
        _enable_mixed_precision(use_tpu=use_tpu, precision_dtype=mixed_precision_dtype)

    return distribution


def common_env_clean(strategy):
    del strategy
    keras.distribution.set_distribution(None)

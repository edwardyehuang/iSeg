# ===================================================================
# MIT License
# Copyright (c) 2024 edwardyehuang (https://github.com/edwardyehuang)
# ===================================================================

import argparse
import os
import sys
import time

rootpath = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir)
)
sys.path.insert(1, rootpath)

import jax
import jax.numpy as jnp
import numpy as np

from iseg.layers.dcnv4 import dcnv4_core_tpu


def _sync(value):
    jax.block_until_ready(value)


def _bench(fn, warmup=5, iterations=20):
    for _ in range(warmup):
        result = fn()
    _sync(result)
    start = time.perf_counter()
    for _ in range(iterations):
        result = fn()
    _sync(result)
    return (time.perf_counter() - start) / iterations * 1000.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", default="256,256,256")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--radius", type=int, default=2)
    args = parser.parse_args()
    if jax.default_backend() != "tpu":
        raise RuntimeError("profile_core_tpu requires the JAX TPU backend")
    height, width, channels = [int(value) for value in args.size.split(",")]
    group = 4
    rng = np.random.default_rng(43)
    value = jnp.asarray(
        rng.normal(size=(args.batch, height, width, channels)), jnp.float32
    )
    offset_mask = jnp.asarray(
        rng.normal(size=(args.batch, height, width, group * 27)), jnp.float32
    )
    forward = jax.jit(
        lambda: dcnv4_core_tpu(
            value, offset_mask, group=group, window_radius=args.radius
        )
    )

    def loss_fn(values, offsets):
        output = dcnv4_core_tpu(
            values, offsets, group=group, window_radius=args.radius
        )
        return jnp.mean(jnp.square(output))

    backward = jax.jit(jax.grad(loss_fn, argnums=(0, 1)))
    fwd_ms = _bench(forward)
    fwd_bwd_ms = _bench(lambda: backward(value, offset_mask))
    print(f"forward: {fwd_ms:.3f} ms")
    print(f"forward + backward: {fwd_bwd_ms:.3f} ms")


if __name__ == "__main__":
    main()

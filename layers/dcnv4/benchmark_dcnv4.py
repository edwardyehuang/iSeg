# ===================================================================
# MIT License
# Copyright (c) 2024 edwardyehuang (https://github.com/edwardyehuang)
# ===================================================================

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

from iseg.layers.dcnv2 import DCNv2
from iseg.layers.dcnv4 import DCNv4


def make_fwd(layer, jit_compile):
    def fn(x):
        return layer(x, training=True)

    return jax.jit(fn) if jit_compile else fn


def make_fwd_bwd(layer, jit_compile):
    trainable = [variable.value for variable in layer.trainable_variables]
    non_trainable = [variable.value for variable in layer.non_trainable_variables]

    def fn(x):
        def loss_fn(weights):
            y, _ = layer.stateless_call(
                weights, non_trainable, x, training=True
            )
            return jnp.mean(jnp.square(y))

        return jax.grad(loss_fn)(trainable)

    return jax.jit(fn) if jit_compile else fn


def bench(fn, x, warmup=10, iters=50):
    for _ in range(warmup):
        result = fn(x)
    jax.block_until_ready(result)
    start = time.perf_counter()
    for _ in range(iters):
        result = fn(x)
    jax.block_until_ready(result)
    return (time.perf_counter() - start) / iters * 1000.0


def bench_config(B, H, W, C, group=4):
    print(f"\n== B={B} H={H} W={W} C={C} group={group} ==")
    rng = np.random.default_rng(41)
    x = jnp.asarray(rng.normal(size=(B, H, W, C)), jnp.float32)
    layers = {
        "dcnv2": DCNv2(filters=C, kernel_size=(3, 3)),
        "dcnv4": DCNv4(kernel_size=3, group=group),
    }
    for layer in layers.values():
        layer(x)
        for variable in layer.trainable_variables:
            if "offset" in variable.name and "kernel" in variable.name:
                variable.assign(
                    jnp.asarray(
                        rng.normal(scale=0.05, size=variable.shape), jnp.float32
                    )
                )

    results = {}
    for name, layer in layers.items():
        for jit_compile in (False, True):
            key = f"{name} {'jit' if jit_compile else 'eager'}"
            t_fwd = bench(make_fwd(layer, jit_compile), x)
            t_fwd_bwd = bench(make_fwd_bwd(layer, jit_compile), x)
            results[key] = (t_fwd, t_fwd_bwd)
            print(f"  {key:14s} fwd={t_fwd:8.3f} ms   fwd+bwd={t_fwd_bwd:8.3f} ms")
    for mode, index in (("fwd", 0), ("fwd+bwd", 1)):
        speedup = results["dcnv2 jit"][index] / results["dcnv4 jit"][index]
        print(f"  >> JIT {mode}: dcnv4 is {speedup:.2f}x vs dcnv2")


def main():
    bench_config(2, 64, 64, 64)
    bench_config(2, 128, 128, 128)
    bench_config(2, 256, 256, 64)
    bench_config(4, 96, 96, 192, group=4)
    bench_config(2, 128, 128, 256, group=4)
    bench_config(1, 256, 256, 256, group=4)


if __name__ == "__main__":
    main()

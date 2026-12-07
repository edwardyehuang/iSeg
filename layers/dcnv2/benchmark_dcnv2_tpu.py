# ===================================================================
# MIT License
# Copyright (c) 2024 edwardyehuang (https://github.com/edwardyehuang)
# ===================================================================

import argparse
import os
import sys

rootpath = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir)
)
sys.path.insert(1, rootpath)

import jax
import jax.numpy as jnp
import numpy as np

from iseg.layers.dcnv2 import DCNv2
from iseg.layers.dcnv2.dcnv2_tpu import DCNv2_TPU
from iseg.layers.dcnv4.benchmark_dcnv4 import bench, make_fwd, make_fwd_bwd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", default="128,128,128")
    parser.add_argument("--batch", type=int, default=1)
    args = parser.parse_args()
    if jax.default_backend() != "tpu":
        raise RuntimeError("benchmark_dcnv2_tpu requires the JAX TPU backend")
    height, width, channels = [int(value) for value in args.size.split(",")]
    rng = np.random.default_rng(54)
    inputs = jnp.asarray(
        rng.normal(size=(args.batch, height, width, channels)), jnp.float32
    )
    layers = {
        "dcnv2": DCNv2(filters=channels, kernel_size=3),
        "dcnv2_exact": DCNv2_TPU(
            filters=channels, kernel_size=3, window_radius="exact"
        ),
        "dcnv2_r2": DCNv2_TPU(filters=channels, kernel_size=3, window_radius=2),
        "dcnv2_r1": DCNv2_TPU(filters=channels, kernel_size=3, window_radius=1),
    }
    for name, layer in layers.items():
        layer(inputs)
        for variable in layer.trainable_variables:
            if "offset" in variable.name and "kernel" in variable.name:
                variable.assign(
                    jnp.asarray(
                        rng.normal(scale=0.05, size=variable.shape), jnp.float32
                    )
                )
        fwd_ms = bench(make_fwd(layer, True), inputs)
        bwd_ms = bench(make_fwd_bwd(layer, True), inputs)
        print(f"{name:12s} fwd={fwd_ms:.3f} ms fwd+bwd={bwd_ms:.3f} ms")


if __name__ == "__main__":
    main()

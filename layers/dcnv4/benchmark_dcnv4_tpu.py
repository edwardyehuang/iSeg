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
import keras

from iseg.layers.dcnv4.benchmark_gpu_vs_tpu import bench_config


FULL_CONFIGS = [
    (128, 128, 128),
    (256, 256, 256),
    (128, 128, 256),
    (64, 64, 256),
    (32, 32, 256),
    (128, 128, 512),
    (64, 64, 512),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--layers", default=None)
    parser.add_argument("--batch", type=int, default=1)
    args = parser.parse_args()
    if jax.default_backend() != "tpu":
        raise RuntimeError(
            "benchmark_dcnv4_tpu requires the JAX TPU backend; "
            "use benchmark_dcnv4.py or benchmark_gpu_vs_tpu.py on GPU"
        )
    if not args.fp32:
        keras.mixed_precision.set_global_policy("mixed_bfloat16")
    layer_filter = args.layers.split(",") if args.layers else None
    configs = FULL_CONFIGS if args.full else FULL_CONFIGS[:2]
    for height, width, channels in configs:
        bench_config(
            args.batch,
            height,
            width,
            channels,
            layer_filter=layer_filter,
        )


if __name__ == "__main__":
    main()

"""Speed comparison of DCNv2 and the DCNv4 sampling tiers under JAX."""

import os
import sys

rootpath = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir)
)
sys.path.insert(1, rootpath)

import jax.numpy as jnp
import numpy as np

from iseg.layers.dcnv2 import DCNv2
from iseg.layers.dcnv4 import DCNv4, DCNv4_TPU
from iseg.layers.dcnv4.benchmark_dcnv4 import bench, make_fwd, make_fwd_bwd


def bench_config(B, H, W, C, group=4, layer_filter=None):
    print(f"\n== B={B} H={H} W={W} C={C} group={group} ==")
    rng = np.random.default_rng(42)
    x = jnp.asarray(rng.normal(size=(B, H, W, C)), jnp.float32)
    layers = {
        "dcnv2": DCNv2(filters=C, kernel_size=(3, 3)),
        "dcnv4(gpu)": DCNv4(kernel_size=3, group=group),
        "dcnv4_tpu_r2": DCNv4_TPU(kernel_size=3, group=group, window_radius=2),
        "dcnv4_tpu_r1": DCNv4_TPU(kernel_size=3, group=group, window_radius=1),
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
        if layer_filter and name not in layer_filter:
            continue
        t_fwd = bench(make_fwd(layer, True), x)
        t_bwd = bench(make_fwd_bwd(layer, True), x)
        results[name] = (t_fwd, t_bwd)
        print(f"  {name:14s} fwd={t_fwd:8.3f} ms   fwd+bwd={t_bwd:8.3f} ms")
    if "dcnv4(gpu)" in results:
        base = results["dcnv4(gpu)"]
        for name in ("dcnv4_tpu_r2", "dcnv4_tpu_r1"):
            if name in results:
                print(
                    f"  >> {name} vs dcnv4(gpu): "
                    f"fwd {base[0] / results[name][0]:.2f}x, "
                    f"fwd+bwd {base[1] / results[name][1]:.2f}x"
                )
    return results


def main():
    bench_config(2, 64, 64, 64)
    bench_config(2, 128, 128, 128)
    bench_config(2, 256, 256, 64)
    bench_config(4, 96, 96, 192)
    bench_config(2, 128, 128, 256)
    bench_config(1, 256, 256, 256)


if __name__ == "__main__":
    main()

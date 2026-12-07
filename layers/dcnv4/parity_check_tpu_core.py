import os
import sys

rootpath = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir)
)
sys.path.insert(1, rootpath)

import jax
import keras

keras.config.set_x64_mode("explicit_x64")

import jax.numpy as jnp
import numpy as np

from iseg.layers.dcnv4.dcnv4 import dcnv4_core
from iseg.layers.dcnv4.dcnv4_tpu import dcnv4_core_tpu


def main():
    rng = np.random.default_rng(7)
    batch, height, width, channels, group = 2, 12, 10, 32, 4
    value = jnp.asarray(
        rng.normal(size=(batch, height, width, channels)), jnp.float64
    )

    def run_pair(offset_mask, window_radius=2, **kwargs):
        reference = dcnv4_core(value, offset_mask, group=group, **kwargs)
        actual = dcnv4_core_tpu(
            value,
            offset_mask,
            group=group,
            window_radius=window_radius,
            **kwargs,
        )
        return float(jnp.max(jnp.abs(reference - actual)))

    om_small = jnp.asarray(
        rng.normal(scale=0.3, size=(batch, height, width, group * 27)),
        jnp.float64,
    )
    diff = run_pair(om_small)
    print("small offsets, R=2: max_abs_diff =", diff)
    assert diff < 1e-10

    om_edge = jnp.asarray(
        rng.uniform(-1.9, 1.9, size=(batch, height, width, group * 27)),
        jnp.float64,
    )
    diff = run_pair(om_edge)
    print("edge offsets (|off|<1.9), R=2: max_abs_diff =", diff)
    assert diff < 1e-10

    om_large = jnp.asarray(
        rng.normal(scale=5.0, size=(batch, height, width, group * 27)),
        jnp.float64,
    )
    print("large offsets (stddev 5), R=2: max_abs_diff =", run_pair(om_large))

    om_cov = jnp.asarray(
        rng.uniform(-7.9, 7.9, size=(batch, height, width, group * 27)),
        jnp.float64,
    )
    diff = run_pair(om_cov, window_radius=8)
    print("offsets in +-7.9, R=8: max_abs_diff =", diff)
    assert diff < 1e-10

    print("dilation=2, R=2:", run_pair(om_small, dilation=(2, 2)))
    om_removed = jnp.asarray(
        rng.normal(scale=0.3, size=(batch, height, width, group * 24)),
        jnp.float64,
    )
    print("remove_center, R=2:", run_pair(om_removed, remove_center=True))
    print("offset_scale=0.5, R=2:", run_pair(om_small, offset_scale=0.5))

    om_big = jnp.asarray(
        rng.normal(scale=6.0, size=(batch, height, width, group * 27)),
        jnp.float32,
    )
    value32 = jnp.asarray(value, jnp.float32)
    gradient = jax.grad(
        lambda offsets: jnp.mean(
            dcnv4_core_tpu(value32, offsets, group=group, window_radius=2)
        )
    )(om_big)
    coverage = float(jnp.mean(jnp.abs(gradient) > 0))
    print("out-of-window grad coverage:", coverage)
    assert coverage > 0

    def reference_loss(values, offsets):
        output = dcnv4_core(values, offsets, group=group)
        return jnp.sum(output**2)

    def window_loss(values, offsets):
        output = dcnv4_core_tpu(
            values, offsets, group=group, window_radius=2
        )
        return jnp.sum(output**2)

    reference_grads = jax.grad(reference_loss, argnums=(0, 1))(value, om_small)
    actual_grads = jax.grad(window_loss, argnums=(0, 1))(value, om_small)
    for name, reference, actual in zip(
        ("value", "offset_mask"), reference_grads, actual_grads
    ):
        diff = float(jnp.max(jnp.abs(reference - actual)))
        print(f"grad {name} diff:", diff)
        assert diff < 1e-10

    om_b = jnp.asarray(om_small, jnp.float32)
    value_b = jnp.asarray(value, jnp.float32)
    reference32 = dcnv4_core(value_b, om_b, group=group)
    actual32 = dcnv4_core_tpu(value_b, om_b, group=group, window_radius=2)
    actual_bf16 = dcnv4_core_tpu(
        jnp.asarray(value_b, jnp.bfloat16),
        jnp.asarray(om_b, jnp.bfloat16),
        group=group,
        window_radius=2,
    )
    print(
        "f32 path diff:",
        float(jnp.max(jnp.abs(reference32 - actual32))),
        "bf16 path diff:",
        float(
            jnp.max(
                jnp.abs(jnp.asarray(actual_bf16, jnp.float32) - reference32)
            )
        ),
    )
    print("JAX parity checks done")


if __name__ == "__main__":
    main()

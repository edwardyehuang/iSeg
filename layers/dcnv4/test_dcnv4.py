# ===================================================================
# MIT License
# Copyright (c) 2024 edwardyehuang (https://github.com/edwardyehuang)
# ===================================================================

import unittest

import jax
import jax.numpy as jnp
import keras
import numpy as np

from iseg.layers.dcnv4 import DCNv4, DCNv4_TPU, dcnv4_core, dcnv4_core_tpu


class DCNv4JaxTest(unittest.TestCase):
    def test_core_gradients_and_window_tier(self):
        rng = np.random.default_rng(9)
        value = jnp.asarray(rng.normal(size=(1, 3, 4, 4)), jnp.float32)
        offset_mask = jnp.asarray(
            rng.normal(scale=0.05, size=(1, 3, 4, 54)), jnp.float32
        )

        def loss_fn(values, offsets):
            return jnp.sum(dcnv4_core(values, offsets, group=2) ** 2)

        loss, gradients = jax.value_and_grad(loss_fn, argnums=(0, 1))(
            value, offset_mask
        )
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(all(np.all(np.isfinite(g)) for g in gradients))
        exact = dcnv4_core(value, offset_mask, group=2)
        window = dcnv4_core_tpu(value, offset_mask, group=2, window_radius=1)
        np.testing.assert_allclose(window, exact, atol=1e-6, rtol=1e-6)
        removed = dcnv4_core(value, offset_mask, group=2, remove_center=True)
        self.assertEqual(removed.shape, value.shape)

    def test_layer_forward_backward_external_jit_and_optimizer(self):
        rng = np.random.default_rng(11)
        value = jnp.asarray(rng.normal(size=(1, 4, 5, 4)), jnp.float32)
        offset = jnp.asarray(rng.normal(size=(1, 4, 5, 3)), jnp.float32)
        layer = DCNv4(
            group=2,
            center_feature_scale=True,
            dw_kernel_size=3,
            use_custom_offset=True,
            use_jit_compile=True,
        )
        layer([value, offset])
        for variable in layer.trainable_variables:
            variable.assign(
                jnp.asarray(rng.normal(scale=0.05, size=variable.shape), jnp.float32)
            )
        trainable = [variable.value for variable in layer.trainable_variables]
        non_trainable = [variable.value for variable in layer.non_trainable_variables]

        def loss_fn(weights, values, offsets):
            output, _ = layer.stateless_call(
                weights, non_trainable, [values, offsets], training=False
            )
            return jnp.sum(output**2)

        loss, gradients = jax.value_and_grad(loss_fn, argnums=(0, 1, 2))(
            trainable, value, offset
        )
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(len(gradients[0]), len(trainable))
        self.assertTrue(all(np.all(np.isfinite(g)) for g in gradients[0]))
        self.assertTrue(np.all(np.isfinite(gradients[1])))
        self.assertTrue(np.all(np.isfinite(gradients[2])))
        output = layer([value, offset], training=False)
        jit_output = jax.jit(
            lambda values, offsets: layer([values, offsets], training=False)
        )(value, offset)
        np.testing.assert_allclose(jit_output, output, atol=2e-3, rtol=2e-3)

        before = [np.asarray(variable.value).copy() for variable in layer.trainable_variables]
        optimizer = keras.optimizers.SGD(learning_rate=1e-3)
        optimizer.build(layer.trainable_variables)
        optimizer.apply(list(gradients[0]), layer.trainable_variables)
        after = [np.asarray(variable.value) for variable in layer.trainable_variables]
        self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(before, after)))

    def test_soft_clipping_config(self):
        layer = DCNv4_TPU(group=2, window_radius=1, without_pointwise=True)
        inputs = jnp.asarray(np.random.default_rng(12).normal(size=(1, 3, 4, 4)), jnp.float32)
        output = layer(inputs)
        self.assertEqual(output.shape, inputs.shape)
        self.assertEqual(DCNv4_TPU.from_config(layer.get_config()).window_radius, 1)


if __name__ == "__main__":
    unittest.main()

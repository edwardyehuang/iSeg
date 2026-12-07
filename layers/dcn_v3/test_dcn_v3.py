# ===================================================================
# MIT License
# Copyright (c) 2024 edwardyehuang (https://github.com/edwardyehuang)
# ===================================================================

import unittest

import jax
import jax.numpy as jnp
import keras
import numpy as np

from iseg.layers.dcn_v3.dcn_v3 import DeformableConvolutionV3
from iseg.layers.dcn_v3.op import dcnv3_op


class DCNv3JaxTest(unittest.TestCase):
    def test_layer_forward_backward_jit_and_optimizer(self):
        rng = np.random.default_rng(7)
        inputs = jnp.asarray(rng.normal(size=(1, 4, 5, 4)), jnp.float32)
        layer = DeformableConvolutionV3(
            filters=4, groups=2, center_feature_scale=True
        )
        layer(inputs)
        for variable in layer.trainable_variables:
            variable.assign(
                jnp.asarray(rng.normal(scale=0.05, size=variable.shape), jnp.float32)
            )
        trainable = [variable.value for variable in layer.trainable_variables]
        non_trainable = [variable.value for variable in layer.non_trainable_variables]

        def loss_fn(weights, values):
            output, _ = layer.stateless_call(
                weights, non_trainable, values, training=False
            )
            return jnp.sum(output**2)

        loss, gradients = jax.value_and_grad(loss_fn, argnums=(0, 1))(
            trainable, inputs
        )
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(len(gradients[0]), len(trainable))
        self.assertTrue(all(np.all(np.isfinite(g)) for g in gradients[0]))
        self.assertTrue(np.all(np.isfinite(gradients[1])))

        output = layer(inputs, training=False)
        jit_output = jax.jit(lambda value: layer(value, training=False))(inputs)
        np.testing.assert_allclose(jit_output, output, atol=2e-3, rtol=2e-3)

        before = [np.asarray(variable.value).copy() for variable in layer.trainable_variables]
        optimizer = keras.optimizers.SGD(learning_rate=1e-3)
        optimizer.build(layer.trainable_variables)
        optimizer.apply(list(gradients[0]), layer.trainable_variables)
        after = [np.asarray(variable.value) for variable in layer.trainable_variables]
        self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(before, after)))

    def test_core_gradients(self):
        rng = np.random.default_rng(8)
        value = jnp.asarray(rng.normal(size=(1, 3, 4, 4)), jnp.float32)
        offset = jnp.asarray(rng.normal(size=(1, 3, 4, 36)), jnp.float32)
        mask = jnp.asarray(rng.normal(size=(1, 3, 4, 18)), jnp.float32)

        def loss_fn(x, offsets, masks):
            output = dcnv3_op(
                x,
                offsets,
                masks,
                kernel_size=(3, 3),
                strides=(1, 1),
                padding="SAME",
                dilation_rate=(1, 1),
                groups=2,
                group_channels=2,
                offset_scale=1.0,
            )
            return jnp.sum(output**2)

        loss, gradients = jax.value_and_grad(loss_fn, argnums=(0, 1, 2))(
            value, offset, mask
        )
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(all(np.all(np.isfinite(g)) for g in gradients))

    def test_channel_mismatch_fails_fast(self):
        layer = DeformableConvolutionV3(filters=8, groups=2)
        with self.assertRaisesRegex(ValueError, "filters to equal input channels"):
            layer(jnp.zeros((1, 4, 4, 4), jnp.float32))


if __name__ == "__main__":
    unittest.main()

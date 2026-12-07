# ===================================================================
# MIT License
# Copyright (c) 2026 edwardyehuang (https://github.com/edwardyehuang)
# ===================================================================

import unittest

import jax
import jax.numpy as jnp
import keras
import numpy as np

from iseg.layers.deformable_attention import (
    DeformableAttention,
    deformable_attention_core,
)


class DeformableAttentionJaxTest(unittest.TestCase):
    def test_cross_attention_forward_backward_and_optimizer(self):
        rng = np.random.default_rng(17)
        query = jnp.asarray(rng.normal(size=(1, 3, 4, 4)), jnp.float32)
        value = jnp.asarray(rng.normal(size=(1, 5, 3, 6)), jnp.float32)
        layer = DeformableAttention(filters=4, num_heads=2, num_points=3)
        layer([query, value])
        for variable in layer.trainable_variables:
            variable.assign(
                jnp.asarray(rng.normal(scale=0.05, size=variable.shape), jnp.float32)
            )
        trainable = [variable.value for variable in layer.trainable_variables]
        non_trainable = [variable.value for variable in layer.non_trainable_variables]

        def loss_fn(weights, queries, values):
            output, _ = layer.stateless_call(
                weights, non_trainable, [queries, values], training=False
            )
            return jnp.sum(output**2)

        loss, gradients = jax.value_and_grad(loss_fn, argnums=(0, 1, 2))(
            trainable, query, value
        )
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(len(gradients[0]), len(trainable))
        self.assertTrue(all(np.all(np.isfinite(g)) for g in gradients[0]))
        self.assertTrue(np.all(np.isfinite(gradients[1])))
        self.assertTrue(np.all(np.isfinite(gradients[2])))

        output = layer([query, value], training=False)
        jit_output = jax.jit(
            lambda queries, values: layer([queries, values], training=False)
        )(query, value)
        np.testing.assert_allclose(jit_output, output, atol=2e-3, rtol=2e-3)

        before = [np.asarray(variable.value).copy() for variable in layer.trainable_variables]
        optimizer = keras.optimizers.SGD(learning_rate=1e-3)
        optimizer.build(layer.trainable_variables)
        optimizer.apply(list(gradients[0]), layer.trainable_variables)
        after = [np.asarray(variable.value) for variable in layer.trainable_variables]
        self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(before, after)))

    def test_core_out_of_bounds_and_gradients(self):
        rng = np.random.default_rng(18)
        value = jnp.asarray(rng.normal(size=(1, 3, 4, 4)), jnp.float32)
        offsets = jnp.asarray(
            rng.normal(scale=3.0, size=(1, 2, 3, 2, 3, 2)), jnp.float32
        )
        weights = jax.nn.softmax(
            jnp.asarray(rng.normal(size=(1, 2, 3, 2, 3)), jnp.float32), axis=-1
        )

        def loss_fn(values, offset_values, attn_values):
            output = deformable_attention_core(
                values, offset_values, attn_values, num_heads=2
            )
            return jnp.sum(output**2)

        loss, gradients = jax.value_and_grad(loss_fn, argnums=(0, 1, 2))(
            value, offsets, weights
        )
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(all(np.all(np.isfinite(g)) for g in gradients))

    def test_identity_and_config(self):
        inputs = jnp.asarray(
            np.random.default_rng(19).normal(size=(1, 3, 4, 4)), jnp.float32
        )
        layer = DeformableAttention(
            num_heads=2,
            num_points=3,
            apply_linear=False,
            apply_output_projection=False,
        )
        layer(inputs)
        layer.offset_bias.assign(keras.ops.zeros_like(layer.offset_bias.value))
        np.testing.assert_allclose(layer(inputs), inputs, atol=1e-6, rtol=1e-6)
        restored = DeformableAttention.from_config(layer.get_config())
        self.assertEqual(restored.num_heads, 2)
        self.assertEqual(restored.num_points, 3)


if __name__ == "__main__":
    unittest.main()

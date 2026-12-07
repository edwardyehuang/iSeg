# ===================================================================
# MIT License
# Copyright (c) 2024 edwardyehuang (https://github.com/edwardyehuang)
# ===================================================================

import unittest

import jax
import jax.numpy as jnp
import keras
import numpy as np

from iseg.layers.dcnv2.dcnv2 import DCNv2_Base
from iseg.layers.dcnv2.dcnv2_tpu import DCNv2_TPU


class DCNv2TPUJaxTest(unittest.TestCase):
    def test_exact_window_gradients_and_optimizer(self):
        rng = np.random.default_rng(51)
        inputs = jnp.asarray(rng.normal(size=(1, 4, 5, 4)), jnp.float32)
        reference = DCNv2_Base(filters=4, kernel_size=3)
        exact = DCNv2_TPU(filters=4, kernel_size=3, window_radius="exact")
        window = DCNv2_TPU(filters=4, kernel_size=3, window_radius=2)
        reference(inputs)
        exact(inputs)
        window(inputs)
        for variable in reference.trainable_variables:
            variable.assign(
                jnp.asarray(rng.normal(scale=0.05, size=variable.shape), jnp.float32)
            )
        for layer in (exact, window):
            for destination, source in zip(
                layer.trainable_variables, reference.trainable_variables
            ):
                destination.assign(source.value)
        np.testing.assert_allclose(exact(inputs), reference(inputs), atol=1e-6)
        np.testing.assert_allclose(window(inputs), reference(inputs), atol=2e-5)

        trainable = [variable.value for variable in window.trainable_variables]
        non_trainable = [variable.value for variable in window.non_trainable_variables]

        def loss_fn(weights, values):
            output, _ = window.stateless_call(
                weights, non_trainable, values, training=False
            )
            return jnp.sum(output**2)

        loss, gradients = jax.value_and_grad(loss_fn, argnums=(0, 1))(
            trainable, inputs
        )
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(all(np.all(np.isfinite(g)) for g in gradients[0]))
        self.assertTrue(np.all(np.isfinite(gradients[1])))

        before = [np.asarray(variable.value).copy() for variable in window.trainable_variables]
        optimizer = keras.optimizers.SGD(learning_rate=1e-3)
        optimizer.build(window.trainable_variables)
        optimizer.apply(list(gradients[0]), window.trainable_variables)
        after = [np.asarray(variable.value) for variable in window.trainable_variables]
        self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(before, after)))

    def test_large_offsets_keep_finite_gradients(self):
        rng = np.random.default_rng(52)
        inputs = jnp.asarray(rng.normal(size=(1, 3, 4, 4)), jnp.float32)
        layer = DCNv2_TPU(filters=4, kernel_size=3, window_radius=1)
        layer(inputs)
        for variable in layer.trainable_variables:
            if "offset" in variable.name:
                variable.assign(
                    jnp.asarray(rng.normal(size=variable.shape), jnp.float32)
                )
        gradients = jax.grad(
            lambda values: jnp.sum(layer(values) ** 2)
        )(inputs)
        self.assertTrue(np.all(np.isfinite(gradients)))


if __name__ == "__main__":
    unittest.main()

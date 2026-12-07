# ===================================================================
# MIT License
# Copyright (c) 2024 edwardyehuang (https://github.com/edwardyehuang)
# ===================================================================

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from iseg.layers.dcnv2 import DCNv2, DCNv2_Base, DCNv2_Flash


class DCNv2FlashJaxTest(unittest.TestCase):
    @staticmethod
    def _build_pair(filters, use_custom_offset, x_shape, dilation=1):
        old = DCNv2_Base(
            filters=filters,
            kernel_size=(3, 3),
            dilation_rate=dilation,
            use_custom_offset=use_custom_offset,
        )
        new = DCNv2_Flash(
            filters=filters,
            kernel_size=(3, 3),
            dilation_rate=dilation,
            use_custom_offset=use_custom_offset,
        )
        inputs = [x_shape, x_shape] if use_custom_offset else x_shape
        old.build(inputs)
        new.build(inputs)
        for destination, source in zip(new.trainable_variables, old.trainable_variables):
            destination.assign(source.value)
        return old, new

    def test_router(self):
        inputs = jnp.asarray(
            np.random.default_rng(1).normal(size=(1, 4, 5, 4)), jnp.float32
        )
        reference = DCNv2_Base(filters=4, kernel_size=3)
        flash = DCNv2_Flash(filters=4, kernel_size=3)
        routed_default = DCNv2(filters=4, kernel_size=3)
        routed_flash = DCNv2(filters=4, kernel_size=3, implementation="flash")
        routed_fallback = DCNv2(filters=4, kernel_size=3, implementation="fallback")
        layers = [reference, flash, routed_default, routed_flash, routed_fallback]
        for layer in layers:
            layer(inputs)
        for layer in layers[1:]:
            for destination, source in zip(
                layer.trainable_variables, reference.trainable_variables
            ):
                destination.assign(source.value)
        np.testing.assert_array_equal(routed_default(inputs), flash(inputs))
        np.testing.assert_array_equal(routed_flash(inputs), flash(inputs))
        np.testing.assert_array_equal(routed_fallback(inputs), reference(inputs))

    def test_flash_equivalence_and_gradients(self):
        rng = np.random.default_rng(2)
        for use_custom_offset, dilation in ((False, 1), (True, 1), (False, 2)):
            with self.subTest(use_custom_offset=use_custom_offset, dilation=dilation):
                inputs = jnp.asarray(rng.normal(size=(1, 4, 5, 4)), jnp.float32)
                old, new = self._build_pair(
                    4, use_custom_offset, tuple(inputs.shape), dilation
                )
                for variable in old.trainable_variables:
                    variable.assign(
                        jnp.asarray(
                            rng.normal(scale=0.05, size=variable.shape),
                            jnp.float32,
                        )
                    )
                for destination, source in zip(
                    new.trainable_variables, old.trainable_variables
                ):
                    destination.assign(source.value)
                layer_inputs = [inputs, inputs] if use_custom_offset else inputs

                def loss_fn(layer, values):
                    output = layer(values)
                    return jnp.sum(output**2)

                old_output = old(layer_inputs)
                new_output = new(layer_inputs)
                np.testing.assert_allclose(new_output, old_output, atol=1e-6)
                old_grad = jax.grad(lambda values: loss_fn(old, values))(layer_inputs)
                new_grad = jax.grad(lambda values: loss_fn(new, values))(layer_inputs)
                for old_value, new_value in zip(
                    jax.tree_util.tree_leaves(old_grad),
                    jax.tree_util.tree_leaves(new_grad),
                ):
                    np.testing.assert_allclose(new_value, old_value, atol=2e-4, rtol=2e-3)

    def test_jit_forward_and_backward(self):
        inputs = jnp.asarray(
            np.random.default_rng(3).normal(size=(1, 4, 5, 4)), jnp.float32
        )
        layer = DCNv2_Flash(filters=4, kernel_size=3)
        output = layer(inputs)
        jit_output = jax.jit(lambda values: layer(values))(inputs)
        np.testing.assert_allclose(jit_output, output, atol=2e-3, rtol=2e-3)
        gradient = jax.jit(jax.grad(lambda values: jnp.sum(layer(values) ** 2)))(
            inputs
        )
        self.assertTrue(np.all(np.isfinite(gradient)))


if __name__ == "__main__":
    unittest.main()

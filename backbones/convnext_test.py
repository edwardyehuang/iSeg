import tempfile
import unittest

import jax
import numpy as np
import keras

from iseg.backbones.convnext import ConvNeXt, build_dilated_convnext


class ConvNeXtTest(unittest.TestCase):
    def build_model(self, **kwargs):
        kwargs.setdefault("depths", [1, 1, 1, 1])
        kwargs.setdefault("filters_list", [8, 16, 24, 32])
        kwargs.setdefault("drop_path_rate", 0.1)
        kwargs.setdefault("return_endpoints", True)
        return ConvNeXt(**kwargs)

    def test_forward_backward_and_jit(self):
        model = self.build_model()
        inputs = keras.ops.convert_to_tensor(
            jax.random.normal(jax.random.key(0), (2, 64, 64, 3))
        )

        endpoints = model(inputs, training=False)
        self.assertIsNone(endpoints[0])
        self.assertEqual(
            [tuple(value.shape) for value in endpoints[1:]],
            [(2, 16, 16, 8), (2, 8, 8, 16), (2, 4, 4, 24), (2, 2, 2, 32)],
        )
        np.testing.assert_allclose(
            np.asarray(model(inputs, training=False)[-1]),
            np.asarray(endpoints[-1]),
            rtol=0,
            atol=0,
        )
        self.assertEqual(tuple(model(inputs, training=True)[-1].shape), (2, 2, 2, 32))

        trainable = [variable.value for variable in model.trainable_variables]
        non_trainable = [variable.value for variable in model.non_trainable_variables]

        def loss_fn(variables):
            outputs, _ = model.stateless_call(
                variables,
                non_trainable,
                inputs,
                training=True,
            )
            return keras.ops.mean(keras.ops.square(outputs[-1]))

        loss, gradients = jax.value_and_grad(loss_fn)(trainable)
        self.assertTrue(np.isfinite(np.asarray(loss)))
        self.assertEqual(len(gradients), len(trainable))
        for gradient in gradients:
            self.assertTrue(np.all(np.isfinite(np.asarray(gradient))))
        self.assertTrue(any(np.any(np.asarray(gradient) != 0) for gradient in gradients))

        jitted = jax.jit(lambda value: model(value, training=False))
        np.testing.assert_allclose(
            np.asarray(jitted(inputs)[-1]),
            np.asarray(endpoints[-1]),
            rtol=1e-5,
            atol=1e-6,
        )

    def test_output_stride_and_keras3_weight_roundtrip(self):
        model = build_dilated_convnext(self.build_model(), output_stride=8)
        inputs = keras.ops.ones((1, 64, 64, 3))
        endpoints = model(inputs, training=False)
        self.assertEqual(tuple(endpoints[-1].shape), (1, 8, 8, 32))
        self.assertEqual(model.stages[-1].blocks[0].dwconv.dilation_rate, (4, 4))
        self.assertEqual(model.downsample_blocks[-1].conv.strides, (1, 1))

        expected = [np.asarray(variable.value) for variable in model.weights]
        with tempfile.NamedTemporaryFile(suffix=".weights.h5") as file:
            model.save_weights(file.name)
            for variable in model.weights:
                variable.assign(keras.ops.zeros_like(variable.value))
            model.load_weights(file.name)
        for variable, value in zip(model.weights, expected):
            np.testing.assert_array_equal(np.asarray(variable.value), value)


if __name__ == "__main__":
    unittest.main()

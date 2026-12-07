import unittest

import jax
import numpy as np
import keras

from iseg.backbones.resnet_common import (
    apply_multi_grid,
    build_atrous_resnet,
    resnet9,
    resnet10,
    resnet18,
    resnet50,
    resnet101,
)


class ResNetTest(unittest.TestCase):
    def test_other_variants_forward(self):
        inputs = keras.ops.ones((1, 32, 32, 3))
        for builder in (resnet9, resnet10, resnet18, resnet101):
            with self.subTest(builder=builder.__name__):
                norm_method = None if builder is resnet9 else "batch_norm"
                model = builder(norm_method=norm_method, return_endpoints=True)
                model = build_atrous_resnet(model, output_stride=16)
                model = apply_multi_grid(model, block_index=-1, grids=[1, 2, 4])
                endpoints = model(inputs, training=False)
                expected_channels = 512 if builder in (resnet9, resnet10, resnet18) else 2048
                self.assertEqual(tuple(endpoints[-1].shape), (1, 2, 2, expected_channels))
                self.assertEqual(
                    tuple(model(inputs, training=True)[-1].shape),
                    (1, 2, 2, expected_channels),
                )

    def test_resnet50_endpoints_backward_and_jit(self):
        model = resnet50(
            use_bias=False,
            norm_method="batch_norm",
            replace_7x7_conv=True,
            slim_behaviour=True,
            return_endpoints=True,
        )
        model = build_atrous_resnet(model, output_stride=16)
        model = apply_multi_grid(model, block_index=-1, grids=[1, 2, 4])
        inputs = keras.ops.convert_to_tensor(
            jax.random.normal(jax.random.key(0), (1, 64, 64, 3))
        )

        endpoints = model(inputs, training=False)
        self.assertEqual(
            [tuple(value.shape) for value in endpoints],
            [
                (1, 32, 32, 128),
                (1, 16, 16, 256),
                (1, 8, 8, 512),
                (1, 4, 4, 1024),
                (1, 4, 4, 2048),
            ],
        )
        self.assertEqual(model.stacks[-1].blocks[-1].atrous_rates, 8)
        self.assertEqual(model.stacks[-1].blocks[-1].strides, 1)
        self.assertEqual(tuple(model(inputs, training=True)[-1].shape), (1, 4, 4, 2048))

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
        outputs = jitted(inputs)
        self.assertEqual(tuple(outputs[-1].shape), (1, 4, 4, 2048))
        self.assertTrue(np.all(np.isfinite(np.asarray(outputs[-1]))))


if __name__ == "__main__":
    unittest.main()

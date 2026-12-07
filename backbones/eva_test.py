import unittest

import jax
import numpy as np
import keras

from iseg.backbones.eva.eva import Eva
from iseg.backbones.eva.patch_dropout import PatchDropout


class EvaTest(unittest.TestCase):
    def build_model(self, **kwargs):
        kwargs.setdefault("pretrain_img_size", 32)
        kwargs.setdefault("pretrain_patch_size", 8)
        kwargs.setdefault("patch_size", 8)
        kwargs.setdefault("embed_filters", 32)
        kwargs.setdefault("depth", 2)
        kwargs.setdefault("num_heads", 4)
        kwargs.setdefault("mlp_ratio", 2.0)
        kwargs.setdefault("swiglu_mlp", True)
        kwargs.setdefault("return_endpoints", True)
        return Eva(**kwargs)

    def test_forward_backward_and_jit(self):
        model = self.build_model(
            qkv_fused=False,
            scale_mlp=True,
            drop_path_rate=0.1,
            name="eva_test",
        )
        inputs = keras.ops.convert_to_tensor(
            jax.random.normal(jax.random.key(0), (2, 32, 32, 3))
        )
        endpoints = model(inputs, training=False)
        self.assertEqual(len(endpoints), 4)
        self.assertEqual(tuple(endpoints[0].shape), (2, 1, 32))
        self.assertEqual(tuple(endpoints[1].shape), (2, 4, 4, 32))
        self.assertEqual(tuple(endpoints[-1].shape), (2, 4, 4, 32))
        self.assertEqual(len(model(inputs, training=True)), 4)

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
        self.assertEqual(tuple(outputs[-1].shape), (2, 4, 4, 32))
        self.assertTrue(np.all(np.isfinite(np.asarray(outputs[-1]))))

    def test_explicit_position_embedding_load_and_dynamic_shape(self):
        model = self.build_model(
            depth=1,
            qkv_fused=True,
            scale_mlp=False,
            name="eva_fused_test",
        )
        model(keras.ops.ones((1, 40, 32, 3)), training=False)
        self.assertEqual(tuple(model.position_embedding.shape), (1, 21, 32))

        source = np.arange(17 * 32, dtype=np.float32).reshape(1, 17, 32) / 1000
        source[:, :1] = 7
        model.assign_position_embedding(source)
        np.testing.assert_array_equal(
            np.asarray(model.position_embedding.value)[:, :1],
            np.full((1, 1, 32), 7, dtype=np.float32),
        )
        model.assign_position_embedding(-source)
        np.testing.assert_array_equal(
            np.asarray(model.position_embedding.value)[:, :1],
            np.full((1, 1, 32), -7, dtype=np.float32),
        )
        with self.assertRaises(ValueError):
            model.assign_position_embedding(np.zeros((1, 18, 32), dtype=np.float32))

        endpoints = model(keras.ops.ones((1, 32, 32, 3)), training=False)
        self.assertEqual(tuple(endpoints[-1].shape), (1, 4, 4, 32))
        self.assertTrue(np.all(np.isfinite(np.asarray(endpoints[-1]))))

    def test_patch_dropout(self):
        layer = PatchDropout(
            prob=0.5,
            num_prefix_tokens=1,
            ordered=True,
            return_indices=True,
            seed=7,
        )
        inputs = keras.ops.convert_to_tensor(
            np.arange(2 * 5 * 3, dtype=np.float32).reshape(2, 5, 3)
        )
        outputs, indices = layer(inputs, training=True)
        self.assertEqual(tuple(outputs.shape), (2, 3, 3))
        self.assertEqual(tuple(indices.shape), (2, 2))
        np.testing.assert_array_equal(np.asarray(outputs[:, :1]), np.asarray(inputs[:, :1]))
        self.assertTrue(np.all(np.diff(np.asarray(indices), axis=1) >= 0))
        eval_outputs, eval_indices = layer(inputs, training=False)
        self.assertIs(eval_outputs, inputs)
        self.assertIsNone(eval_indices)


if __name__ == "__main__":
    unittest.main()

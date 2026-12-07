import sys
import unittest
from types import SimpleNamespace

import jax
import keras
import numpy as np

from iseg.backbones.convnext_v2 import ConvNeXtV2, build_dilated_convnext
from iseg.backbones.efficientnet import EfficientNet, build_dilated_efficientnet
from iseg.backbones.hrnet import HighResolutionNet
from iseg.backbones.intern_image.cross_attention import CrossAttention
from iseg.backbones.intern_image.deformable_conv import DeformableConvolutionV3
from iseg.backbones.intern_image.intern_image import InternImage
from iseg.backbones.mlp_mixer import MLPMixer
from iseg.backbones.moat.moat import MOAT
from iseg.backbones.mobilenetv2_common import MobileNetV2, build_atrous_mobilenetv2
from iseg.backbones.placeholder import PlaceHolder
from iseg.backbones.swin import SwinTransformerModel
from iseg.backbones.utils.drop_path import DropPath
from iseg.backbones.utils.layerwise_decay import decay_layers_lr
from iseg.backbones.utils.resnetutil import hook_aux_loss_layer
from iseg.backbones.xception_common import Xception, build_atrous_xception


class RemainingBackbonesTest(unittest.TestCase):
    def assert_forward_backward(self, model, input_shape, expected_shape, seed=0):
        inputs = keras.ops.convert_to_tensor(jax.random.normal(jax.random.key(seed), input_shape))
        outputs = model(inputs, training=False)
        value = outputs[-1] if isinstance(outputs, (list, tuple)) else outputs
        self.assertEqual(tuple(value.shape), expected_shape)
        self.assertTrue(np.all(np.isfinite(np.asarray(value))))

        training_outputs = model(inputs, training=True)
        training_value = training_outputs[-1] if isinstance(training_outputs, (list, tuple)) else training_outputs
        self.assertTrue(np.all(np.isfinite(np.asarray(training_value))))

        trainable = [variable.value for variable in model.trainable_variables]
        non_trainable = [variable.value for variable in model.non_trainable_variables]

        def loss_fn(variables):
            result, _ = model.stateless_call(variables, non_trainable, inputs, training=True)
            result = result[-1] if isinstance(result, (list, tuple)) else result
            return keras.ops.mean(keras.ops.square(result))

        loss, gradients = jax.value_and_grad(loss_fn)(trainable)
        self.assertTrue(np.isfinite(np.asarray(loss)))
        self.assertEqual(len(gradients), len(trainable))
        for gradient in gradients:
            self.assertTrue(np.all(np.isfinite(np.asarray(gradient))))
        self.assertTrue(any(np.any(np.asarray(gradient) != 0) for gradient in gradients))
        return outputs, trainable, gradients

    def test_mlp_mixer(self):
        model = MLPMixer(filters=8, patch_size=4, num_blocks=2, token_filters=4, channel_filters=16)
        self.assert_forward_backward(model, (1, 16, 16, 3), (1, 16, 8))

    def test_xception(self):
        model = Xception(return_endpoints=True)
        model.add_xception_block([8, 8, 8], strides=2, skip_connection=2)
        model.add_xception_block([8, 8, 16], strides=1, skip_connection=2, activation=True)
        model = build_atrous_xception(model, output_stride=4)
        self.assert_forward_backward(model, (1, 32, 32, 3), (1, 8, 8, 16))

    def test_mobilenet_v2(self):
        model = MobileNetV2(alpha=0.25, return_endpoints=True)
        model = build_atrous_mobilenetv2(model, output_stride=16)
        self.assert_forward_backward(model, (1, 32, 32, 3), (1, 2, 2, 1280))

    def test_efficientnet(self):
        blocks_args = [
            dict(
                kernel_size=3,
                repeats=1,
                filters_in=32,
                filters_out=16,
                expand_ratio=1,
                id_skip=True,
                strides=1,
                se_ratio=0.25,
            ),
            dict(
                kernel_size=3,
                repeats=1,
                filters_in=16,
                filters_out=24,
                expand_ratio=2,
                id_skip=True,
                strides=2,
                se_ratio=0.25,
            ),
        ]
        model = EfficientNet(1.0, 1.0, blocks_args=blocks_args, use_top=False, return_endpoints=True)
        model = build_dilated_efficientnet(model, output_stride=4)
        self.assert_forward_backward(model, (1, 32, 32, 3), (1, 8, 8, 24))

    def test_hrnet(self):
        model = HighResolutionNet(stage1_filters=8, stage1_num_blokcs=1, return_endpoints=True)
        model.add_stage(1, [8, 16], num_blocks_list=[1, 1])
        model.add_stage(1, [8, 16, 32], num_blocks_list=[1, 1, 1])
        outputs, _, _ = self.assert_forward_backward(model, (1, 32, 32, 3), (1, 8, 8, 56))
        self.assertEqual(
            [tuple(value.shape) for value in outputs[:-1]],
            [(1, 8, 8, 8), (1, 4, 4, 16), (1, 2, 2, 32)],
        )

    def test_swin(self):
        model = SwinTransformerModel(
            embed_dim=8,
            depths=[1, 2, 1, 1],
            num_heads=[2, 2, 2, 2],
            window_size=2,
            use_absolute_pos_embed=True,
            return_endpoints=True,
        )
        outputs, _, _ = self.assert_forward_backward(model, (1, 35, 35, 3), (1, 2, 2, 64))
        self.assertEqual(
            [tuple(value.shape) for value in outputs],
            [(1, 9, 9, 8), (1, 9, 9, 8), (1, 5, 5, 16), (1, 3, 3, 32), (1, 2, 2, 64)],
        )

    def test_convnext_v2(self):
        model = ConvNeXtV2(
            depths=[1, 1, 1, 1],
            filters_list=[8, 16, 24, 32],
            drop_path_rate=0.1,
            return_endpoints=True,
        )
        model = build_dilated_convnext(model, output_stride=8)
        self.assert_forward_backward(model, (1, 32, 32, 3), (1, 4, 4, 32))

    def test_moat(self):
        model = MOAT(
            stem_size=[8, 8],
            block_type_list=["mbconv", "mbconv", "moat", "moat"],
            num_blocks=[1, 1, 1, 1],
            hidden_size=[8, 16, 16, 32],
            head_size=8,
            expansion_rate=2,
            window_size=[None, None, None, [2, 2]],
            position_embedding_size=[None, None, 2, 2],
            use_checkpointing_for_attention=True,
            survival_prob=0.9,
            return_endpoints=True,
        )
        outputs, variables, gradients = self.assert_forward_backward(
            model, (1, 64, 64, 3), (1, 2, 2, 32)
        )
        self.assertEqual(
            [tuple(value.shape) for value in outputs],
            [(1, 32, 32, 8), (1, 16, 16, 8), (1, 8, 8, 16), (1, 4, 4, 16), (1, 2, 2, 32)],
        )
        position_indices = [
            index
            for index, variable in enumerate(model.trainable_variables)
            if "relative_position_embedding" in variable.path
        ]
        self.assertTrue(position_indices)
        self.assertTrue(any(np.any(np.asarray(gradients[index]) != 0) for index in position_indices))

    def test_intern_image(self):
        model = InternImage(
            stem_filters=8,
            depths=[1, 1, 1, 1],
            groups=[2, 2, 2, 2],
            mlp_ratio=2,
            drop_path_rate=0.1,
            layer_scale=0.1,
            use_center_feature_scale=True,
            return_endpoints=True,
        )
        outputs, _, _ = self.assert_forward_backward(model, (1, 32, 32, 3), (1, 1, 1, 64))
        self.assertEqual(
            [tuple(value.shape) for value in outputs],
            [(1, 16, 16, 4), (1, 8, 8, 8), (1, 4, 4, 16), (1, 2, 2, 32), (1, 1, 1, 64)],
        )

    def test_dcn_center_sampling(self):
        from iseg.backbones.intern_image.deformable_conv import dcnv3_op

        inputs = keras.ops.convert_to_tensor(jax.random.normal(jax.random.key(8), (1, 5, 7, 8)))
        offset = keras.ops.zeros((1, 5, 7, 2 * 2 * 9))
        mask = np.zeros((1, 5, 7, 2 * 9), dtype="float32")
        mask[..., 4::9] = 1.0
        output = dcnv3_op(
            inputs,
            offset,
            mask,
            kernel_size=[3, 3],
            strides=[1, 1],
            padding="SAME",
            dilation_rate=[1, 1],
            groups=2,
            group_channels=4,
            offset_scale=1.0,
        )
        np.testing.assert_allclose(np.asarray(output), np.asarray(inputs), rtol=1e-6, atol=1e-6)

    def test_intern_image_dcn_and_cross_attention(self):
        inputs = keras.ops.convert_to_tensor(jax.random.normal(jax.random.key(9), (1, 8, 8, 8)))
        dcn = DeformableConvolutionV3(filters=8, groups=2, center_feature_scale=True)
        attention = CrossAttention(num_heads=2)
        dcn(inputs)
        attention(inputs)

        variables = [variable.value for variable in dcn.trainable_variables + attention.trainable_variables]
        non_trainable = [variable.value for variable in dcn.non_trainable_variables + attention.non_trainable_variables]

        def loss_fn(values):
            split = len(dcn.trainable_variables)
            dcn_output, _ = dcn.stateless_call(values[:split], non_trainable, inputs, training=True)
            attention_output, _ = attention.stateless_call(values[split:], [], inputs, training=True)
            return keras.ops.mean(keras.ops.square(dcn_output)) + keras.ops.mean(keras.ops.square(attention_output))

        loss, gradients = jax.value_and_grad(loss_fn)(variables)
        self.assertTrue(np.isfinite(np.asarray(loss)))
        self.assertEqual(len(gradients), len(variables))
        self.assertTrue(all(np.all(np.isfinite(np.asarray(gradient))) for gradient in gradients))
        self.assertTrue(any(np.any(np.asarray(gradient) != 0) for gradient in gradients))

    def test_utils_and_placeholder(self):
        inputs = keras.ops.convert_to_tensor(jax.random.normal(jax.random.key(10), (2, 4, 4, 3)))
        drop_path = DropPath(0.25, seed=7)
        self.assertEqual(tuple(drop_path(inputs, training=False).shape), (2, 4, 4, 3))
        self.assertEqual(tuple(drop_path(inputs, training=True).shape), (2, 4, 4, 3))

        dense = keras.layers.Dense(4)
        dense(keras.ops.ones((1, 3)))
        decay_layers_lr([dense], rate=0.5)
        self.assertTrue(all(variable.lr_multiplier == 2.0 for variable in dense.trainable_weights))

        target_block = SimpleNamespace(blocks=[keras.layers.ReLU()])
        model = SimpleNamespace(stacks=[target_block])
        get_hooked_input = hook_aux_loss_layer(model)
        target_block.blocks[0](inputs)
        np.testing.assert_array_equal(np.asarray(get_hooked_input()), np.asarray(inputs))

        previous = sys.modules.get("placeholder_func")
        sys.modules["placeholder_func"] = keras.layers.ReLU()
        try:
            np.testing.assert_array_equal(
                np.asarray(PlaceHolder(inputs)), np.asarray(keras.activations.relu(inputs))
            )
        finally:
            if previous is None:
                del sys.modules["placeholder_func"]
            else:
                sys.modules["placeholder_func"] = previous


if __name__ == "__main__":
    unittest.main()

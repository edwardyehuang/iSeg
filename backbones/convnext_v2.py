# ================================================================
# MIT License
# Copyright (c) 2023 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

# This code implemented https://arxiv.org/pdf/2301.00808.pdf

import keras
import numpy as np

from iseg.backbones.utils.drop_path import DropPath
from iseg.backbones.utils.layerwise_decay import decay_layers_lr
from iseg.utils.slash_utils import replace_slash as _N


class GlobalResponseNormlizationLayer(keras.layers.Layer):

    def __init__(self, trainable=True, epsilon=1e-6, name=None):
        super().__init__(trainable=trainable, name=_N(name))
        self.epsilon = epsilon

    def build(self, input_shape):

        channels = input_shape[-1]

        self.gamma = self.add_weight(
            name="gamma",
            shape=[1, 1, 1, channels],
            trainable=self.trainable,
            initializer="zeros",
            dtype="float32",
        )

        self.beta = self.add_weight(
            name="beta",
            shape=[1, 1, 1, channels],
            trainable=self.trainable,
            initializer="zeros",
            dtype="float32",
        )

        super().build(input_shape)

    def call(self, inputs, training=None):

        x = keras.ops.cast(inputs, "float32")
        beta = keras.ops.cast(self.beta, "float32")
        gamma = keras.ops.cast(self.gamma, "float32")

        gx = keras.ops.sqrt(keras.ops.sum(keras.ops.square(x), axis=(1, 2), keepdims=True) + self.epsilon)
        nx = gx / (keras.ops.mean(gx, axis=-1, keepdims=True) + self.epsilon)

        x = gamma * (x * nx) + beta + x

        return keras.ops.cast(x, inputs.dtype)


class Block(keras.Model):
    def __init__(self, filters, drop_path_prob=0.0, name=None):

        super().__init__(name=_N(name))

        self.drop_path_prob = drop_path_prob
        self.filters = filters

        self.dwconv = keras.layers.DepthwiseConv2D(kernel_size=7, padding="same", name=_N(f"{self.name}/dwconv"))
        self.norm = keras.layers.LayerNormalization(epsilon=1e-6, name=_N(f"{self.name}/norm"))
        self.pwconv1 = keras.layers.Dense(units=4 * filters, name=_N(f"{self.name}/pwconv1"))
        self.grn = GlobalResponseNormlizationLayer(trainable=self.trainable, name=_N(f"{self.name}/grn"))
        self.pwconv2 = keras.layers.Dense(units=filters, name=_N(f"{self.name}/pwconv2"))
        self.drop_path = DropPath(drop_path_prob)

    def call(self, inputs, training=None):

        x = self.dwconv(inputs)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = keras.activations.gelu(x)
        x = self.grn(x)
        x = self.pwconv2(x)
        x = self.drop_path(x, training=training)
        x = x + keras.ops.cast(inputs, x.dtype)

        return x


class DownSampleLayer(keras.Model):
    def __init__(self, filters=96, strides=2, swap=False, name=None):
        super().__init__(name=_N(name))

        self.swap = swap
        names = ["1", "0"] if swap else ["0", "1"]

        self.norm = keras.layers.LayerNormalization(epsilon=1e-6, name=_N(f"{self.name}/{names[0]}"))
        self.conv = keras.layers.Conv2D(
            filters=filters,
            kernel_size=strides,
            strides=strides,
            padding="same",
            name=_N(f"{self.name}/{names[1]}"),
        )

    def call(self, inputs, training=None):

        if self.swap:
            return self.norm(self.conv(inputs))
        return self.conv(self.norm(inputs))


class Stage(keras.Model):
    def __init__(self, filters=96, depth=3, drop_path_probs=[], name=None):

        super().__init__(name=_N(name))

        assert len(drop_path_probs) == 0 or len(drop_path_probs) == depth

        self.blocks = [
            Block(
                filters=filters,
                drop_path_prob=drop_path_probs[i],
                name=_N(f"{self.name}/{i}"),
            )
            for i in range(depth)
        ]

    def call(self, inputs, training=None):

        x = inputs

        for block in self.blocks:
            x = block(x, training=training)

        return x


class ConvNeXtV2(keras.Model):
    def __init__(
        self,
        depths=[3, 3, 9, 3],
        filters_list=[96, 192, 384, 768],
        drop_path_rate=0.0,
        return_endpoints=False,
        name=None,
    ):
        super().__init__(name=_N(name))

        self.return_endpoints = return_endpoints

        num_stage = len(depths)
        assert num_stage == len(filters_list)

        drop_path_rates = np.linspace(0.0, drop_path_rate, sum(depths))

        self.downsample_blocks = []
        self.stages = []

        cur = 0

        for i in range(num_stage):
            self.downsample_blocks += [
                DownSampleLayer(
                    filters=filters_list[i],
                    strides=4 if i == 0 else 2,
                    swap=i == 0,
                    name=_N(f"downsample_layers/{i}"),
                )
            ]

            self.stages += [
                Stage(
                    filters=filters_list[i],
                    depth=depths[i],
                    drop_path_probs=drop_path_rates[cur : cur + depths[i]],
                    name=_N(f"stages/{i}"),
                )
            ]

            cur += depths[i]

    def call(self, inputs, training=None):

        x = inputs
        endpoints = [None]

        for i in range(len(self.stages)):
            x = self.downsample_blocks[i](x, training=training)
            x = self.stages[i](x, training=training)
            endpoints += [x]

        if self.return_endpoints:
            return endpoints

        return x

    def decay_lr(self, rate=0.99):

        stages = list(self.stages)
        stages.reverse()
        decay_layers_lr(stages, rate=rate)


def convnext_v2_nano(return_endpoints=False):

    return ConvNeXtV2(
        depths=[2, 2, 8, 2],
        filters_list=[80, 160, 320, 640],
        return_endpoints=return_endpoints,
        drop_path_rate=0.1,
    )


def convnext_v2_tiny(return_endpoints=False):

    return ConvNeXtV2(
        depths=[3, 3, 9, 3],
        filters_list=[96, 192, 384, 768],
        return_endpoints=return_endpoints,
        drop_path_rate=0.1,
    )


def convnext_v2_large(return_endpoints=False):

    return ConvNeXtV2(
        depths=[3, 3, 27, 3],
        filters_list=[192, 384, 768, 1536],
        return_endpoints=return_endpoints,
        drop_path_rate=0.3,
    )


def convnext_v2_huge(return_endpoints=False):

    return ConvNeXtV2(
        depths=[3, 3, 27, 3],
        filters_list=[352, 704, 1408, 2816],
        return_endpoints=return_endpoints,
        drop_path_rate=0.4,
    )


def build_dilated_convnext(model: ConvNeXtV2, output_stride=32):

    num_stages = len(model.stages)
    current_os = 1
    current_dilation = 1

    for i in range(num_stages):

        if current_os >= output_stride:
            current_dilation *= model.downsample_blocks[i].conv.strides[0]
            model.downsample_blocks[i].conv.strides = (1, 1)
            model.downsample_blocks[i].conv.dilation_rate = (current_dilation, current_dilation)

            for block in model.stages[i].blocks:
                block.dwconv.strides = (1, 1)
                block.dwconv.dilation_rate = (current_dilation, current_dilation)

        else:
            current_os *= model.downsample_blocks[i].conv.strides[0]

    return model

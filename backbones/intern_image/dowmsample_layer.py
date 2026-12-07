# ===================================================================
# MIT License
# Copyright (c) 2024 edwardyehuang (https://github.com/edwardyehuang)
# ===================================================================

import keras

from iseg.utils.slash_utils import replace_slash as _N

LAYER_NORM_EPSILON = 1e-6


class DownsampleLayer(keras.Model):
    def __init__(self, name=None):
        super().__init__(name=_N(name))

    def build(self, input_shape):
        input_channel = input_shape[-1]
        self.conv = keras.layers.Conv2D(
            input_channel * 2,
            kernel_size=3,
            strides=2,
            padding="same",
            use_bias=False,
            name=_N(f"{self.name}/conv"),
        )
        self.norm = keras.layers.LayerNormalization(
            epsilon=LAYER_NORM_EPSILON, name=_N(f"{self.name}/norm")
        )
        super().build(input_shape)

    def call(self, inputs, training=False):
        return self.norm(self.conv(inputs))

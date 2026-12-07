# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras

from iseg.utils.slash_utils import replace_slash as _N


class MLPBlock(keras.Model):
    def __init__(self, filters, name=None):
        super().__init__(name=_N(name))

        self.filters = filters
        self.dense0 = keras.layers.Dense(self.filters, activation=keras.activations.gelu, name="dense0")

    def build(self, input_shape):
        self.dense1 = keras.layers.Dense(input_shape[-1], name="dense1")
        super().build(input_shape)

    def call(self, inputs, training=None):
        return self.dense1(self.dense0(inputs))


class MixerBlock(keras.Model):
    def __init__(self, token_filters, channel_filters, name=None):
        super().__init__(name=_N(name))

        self.norm_0 = keras.layers.LayerNormalization()
        self.norm_1 = keras.layers.LayerNormalization()

        self.token_mixing = MLPBlock(token_filters, name="token_mixing")
        self.channel_mixing = MLPBlock(channel_filters, name="channel_mixing")

    def call(self, inputs, training=None):

        x = self.norm_0(inputs)
        x = keras.ops.transpose(x, [0, 2, 1])
        x = self.token_mixing(x)
        x = keras.ops.transpose(x, [0, 2, 1])

        identity = inputs + x
        x = self.norm_1(identity)
        x = self.channel_mixing(x)

        return identity + x


class MLPMixer(keras.Model):
    def __init__(self, filters=768, patch_size=16, num_blocks=12, token_filters=384, channel_filters=3072, name=None):

        super().__init__(name=_N(name))

        self.filters = filters
        self.patch_size = patch_size
        self.num_blocks = num_blocks
        self.token_filters = token_filters
        self.channel_filters = channel_filters

        self.stem = keras.layers.Conv2D(self.filters, self.patch_size, self.patch_size, name="stem")
        self.blocks = [
            MixerBlock(self.token_filters, self.channel_filters, name=f"mixer_block_{i}")
            for i in range(self.num_blocks)
        ]
        self.pre_head_layer_norm = keras.layers.LayerNormalization(name="pre_head_layer_norm")

    def call(self, inputs, training=None):

        x = self.stem(inputs)
        batch_size, height, width, channels = x.shape
        x = keras.ops.reshape(x, [-1, height * width, channels])

        for block in self.blocks:
            x = block(x, training=training)

        return self.pre_head_layer_norm(x)


def mixer_b16():

    return MLPMixer(
        filters=768, patch_size=16, num_blocks=12, token_filters=384, channel_filters=3072, name="Mixer-B_16"
    )


def mixer_l16():

    return MLPMixer(
        filters=1024, patch_size=16, num_blocks=24, token_filters=512, channel_filters=4096, name="Mixer-L_16"
    )

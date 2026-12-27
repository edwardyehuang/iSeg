import math

import keras

from iseg.utils.slash_utils import replace_slash as _N


class PatchEmbed(keras.Model):
    def __init__(self, patch_size, embed_dim, in_chans=3, name=None):
        super().__init__(name=_N(name))
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.in_chans = in_chans

    def build(self, input_shape):
        std = math.sqrt(1.0 / (self.in_chans * self.patch_size**2))
        self.proj = keras.layers.Conv2D(
            self.embed_dim,
            kernel_size=self.patch_size,
            strides=self.patch_size,
            kernel_initializer=keras.initializers.RandomUniform(-std, std),
            bias_initializer=keras.initializers.RandomUniform(-std, std),
            name="proj",
        )
        super().build(input_shape)

    def call(self, inputs):
        return self.proj(inputs)

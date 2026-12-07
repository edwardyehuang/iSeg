import keras

from iseg.utils.keras3_utils import _N


class SqueezeAndExcitationModule(keras.Model):
    def __init__(self, ratio=16, activation="relu", use_bias=True, name=None):
        super().__init__(name=_N(name))
        self.ratio = ratio
        self.activation = keras.activations.get(activation)
        self.use_bias = use_bias

    def build(self, input_shape):
        filters = input_shape[-1]
        self.down_conv = keras.layers.Conv2D(
            int(filters / self.ratio), (1, 1), use_bias=self.use_bias, name="down_conv"
        )
        self.expand_conv = keras.layers.Conv2D(
            filters, (1, 1), use_bias=self.use_bias, name="expand_conv"
        )
        super().build(input_shape)

    def call(self, inputs, training=None):
        x = keras.ops.mean(inputs, axis=(1, 2), keepdims=True)
        x = self.down_conv(x)
        x = self.activation(x)
        x = self.expand_conv(x)
        x = keras.ops.sigmoid(x)
        x = keras.ops.cast(x, inputs.dtype)
        return x * inputs

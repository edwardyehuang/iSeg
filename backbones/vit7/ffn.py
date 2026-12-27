import keras

from iseg.utils.slash_utils import replace_slash as _N


def _dense(units, name):
    return keras.layers.Dense(
        units,
        kernel_initializer=keras.initializers.TruncatedNormal(stddev=0.02),
        name=name,
    )


class SwiGLUFFN(keras.Model):
    def __init__(self, dim, hidden_features, align_to=64, name=None):
        super().__init__(name=_N(name))
        hidden_features = int(hidden_features * 2 / 3)
        self.hidden_features = hidden_features + (-hidden_features % align_to)
        self.dim = dim

    def build(self, input_shape):
        self.w1 = _dense(self.hidden_features, "w1")
        self.w2 = _dense(self.hidden_features, "w2")
        self.w3 = _dense(self.dim, "w3")
        super().build(input_shape)

    def call(self, inputs):
        return self.w3(keras.activations.silu(self.w1(inputs)) * self.w2(inputs))


class Mlp(keras.Model):
    def __init__(self, dim, hidden_features, name=None):
        super().__init__(name=_N(name))
        self.dim = dim
        self.hidden_features = hidden_features

    def build(self, input_shape):
        self.fc1 = _dense(self.hidden_features, "fc1")
        self.fc2 = _dense(self.dim, "fc2")
        super().build(input_shape)

    def call(self, inputs):
        return self.fc2(keras.activations.gelu(self.fc1(inputs)))

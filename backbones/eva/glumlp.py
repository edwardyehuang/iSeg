# ====================================================================
# MIT License
# Copyright (c) 2024 edwardyehuang (https://github.com/edwardyehuang)
# ====================================================================

import keras

from iseg.utils.slash_utils import replace_slash as _N

LAYER_NORM_EPSILON = 1e-6


class GluMlp(keras.Model):
    def __init__(
        self,
        hidden_filters=None,
        output_filters=None,
        activation="sigmoid",
        use_bias=True,
        use_norm=True,
        dropout_rate=0.0,
        use_conv=False,
        gate_last=True,
        trainable=True,
        name=None,
    ):
        super().__init__(trainable=trainable, name=_N(name))

        self.hidden_filters = hidden_filters
        self.output_filters = output_filters
        self.activation = keras.activations.get(activation)
        self.use_bias = use_bias
        self.use_norm = use_norm
        self.dropout_rate = dropout_rate
        self.use_conv = use_conv
        self.gate_last = gate_last

    def build_fc(self, filters, name=None):
        if self.use_conv:
            return keras.layers.Conv2D(
                filters,
                kernel_size=1,
                use_bias=self.use_bias,
                name=name,
            )
        return keras.layers.Dense(
            filters,
            use_bias=self.use_bias,
            name=name,
        )

    def build(self, input_shape):
        input_channels = input_shape[-1]
        output_filters = self.output_filters or input_channels
        hidden_filters = self.hidden_filters or input_channels
        assert hidden_filters % 2 == 0

        self.fc1 = self.build_fc(hidden_filters, name=_N(f"{self.name}/fc1"))
        self.drop1 = keras.layers.Dropout(rate=self.dropout_rate, name="drop1")
        self.norm = (
            keras.layers.LayerNormalization(
                epsilon=LAYER_NORM_EPSILON,
                name=_N(f"{self.name}/norm"),
            )
            if self.use_norm
            else None
        )
        self.fc2 = self.build_fc(output_filters, name=_N(f"{self.name}/fc2"))
        self.drop2 = keras.layers.Dropout(rate=self.dropout_rate, name="drop2")

        super().build(input_shape)

    def call(self, inputs, training=None):
        x = self.fc1(inputs)
        x1, x2 = keras.ops.split(x, 2, axis=-1)
        if self.gate_last:
            x = x1 * self.activation(x2)
        else:
            x = self.activation(x1) * x2

        x = self.drop1(x, training=training)
        if self.norm is not None:
            x = self.norm(x)
        x = self.fc2(x)
        x = self.drop2(x, training=training)
        return x

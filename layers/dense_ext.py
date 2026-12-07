# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras


class DenseExt(keras.layers.Layer):
    def __init__(
        self,
        units,
        use_bias=False,
        kernel_initializer="glorot_uniform",
        kernel_regularizer=None,
        bias_initializer="zeros",
        bias_regularizer=None,
        name=None,
    ):
        super().__init__(name="DenseExt" if name is None else name)
        self.units = units
        self.kernel_initializer = keras.initializers.get(kernel_initializer)
        self.kernel_regularizer = keras.regularizers.get(kernel_regularizer)
        self.use_bias = use_bias
        if self.use_bias:
            self.bias_initializer = keras.initializers.get(bias_initializer)
            self.bias_regularizer = keras.regularizers.get(bias_regularizer)

    def build(self, input_shape):
        self.kernel = self.add_weight(
            name="kernel",
            shape=(int(input_shape[-1]), self.units),
            initializer=self.kernel_initializer,
            regularizer=self.kernel_regularizer,
            dtype=self.dtype,
            trainable=True,
        )
        if self.use_bias:
            self.bias = self.add_weight(
                name="bias",
                shape=(self.units,),
                initializer=self.bias_initializer,
                regularizer=self.bias_regularizer,
                dtype=self.dtype,
                trainable=True,
            )
        super().build(input_shape)

    def call(self, inputs):
        x = keras.ops.expand_dims(inputs, axis=-1)
        weight = keras.ops.expand_dims(self.kernel, axis=0)
        x = keras.ops.sum(x * weight, axis=1)
        if self.use_bias:
            x = x + self.bias
        return x

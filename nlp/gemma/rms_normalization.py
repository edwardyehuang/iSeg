# Copyright 2024 The KerasNLP Authors
# Licensed under the Apache License, Version 2.0.

import keras


class RMSNormalization(keras.layers.Layer):
    """Gemma RMS normalization with a zero-initialized `1 + scale` gain."""

    def __init__(self, epsilon=1e-6, **kwargs):
        super().__init__(**kwargs)
        self.epsilon = epsilon

    def build(self, input_shape):
        self.scale = self.add_weight(
            name="scale",
            trainable=True,
            shape=(input_shape[-1],),
            initializer="zeros",
        )
        self.built = True

    def call(self, x):
        output_dtype = x.dtype
        x = keras.ops.cast(x, "float32")
        scale = keras.ops.cast(self.scale, "float32")
        variance = keras.ops.mean(keras.ops.square(x), axis=-1, keepdims=True)
        normed = x * keras.ops.rsqrt(variance + self.epsilon)
        return keras.ops.cast(normed * (1.0 + scale), output_dtype)

    def get_config(self):
        return {**super().get_config(), "epsilon": self.epsilon}

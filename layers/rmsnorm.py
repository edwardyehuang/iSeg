import keras


class RMSNormalization(keras.layers.Layer):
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
        super().build(input_shape)

    def call(self, x):
        input_dtype = x.dtype
        x = keras.ops.cast(x, "float32")
        scale = keras.ops.cast(self.scale, "float32")
        variance = keras.ops.mean(keras.ops.square(x), axis=-1, keepdims=True)
        normalized = x * keras.ops.reciprocal(
            keras.ops.sqrt(variance + self.epsilon)
        )
        normalized = normalized * (1 + scale)
        return keras.ops.cast(normalized, input_dtype)

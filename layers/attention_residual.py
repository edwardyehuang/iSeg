import keras

from iseg.layers.rmsnorm import RMSNormalization


class AttentionResidual(keras.Model):
    """Full Attention Residual from Kimi Team (arXiv:2603.15031).

    Each value is either the initial embedding or the unaccumulated output of
    one Attention/FFN sublayer. Attention is performed over the leading depth
    axis independently for every spatial position.
    """

    def build(self, input_shape):
        channels = input_shape[0][-1]
        if channels is None:
            raise ValueError("AttentionResidual requires a known channel dimension")

        self.key_norm = RMSNormalization(epsilon=1e-6, name="key_rms_norm")
        self.pseudo_query = self.add_weight(
            name="pseudo_query",
            shape=(channels,),
            initializer="zeros",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, values):
        if not isinstance(values, (list, tuple)) or not values:
            raise ValueError("AttentionResidual expects a non-empty list of tensors")

        values = keras.ops.stack(values, axis=0)  # [S, B, H, W, C]
        keys = self.key_norm(values)  # [S, B, H, W, C]

        # A zero-initialized pseudo-query gives uniform depth weights at the
        # start of training, as required by the paper. Accumulate the logits
        # and softmax in float32 so mixed precision cannot destabilize them.
        logits = keras.ops.sum(
            keras.ops.cast(keys, "float32")
            * keras.ops.cast(self.pseudo_query, "float32"),
            axis=-1,
        )  # [S, B, H, W]
        if len(values) == 1:
            weights = keras.ops.ones_like(logits)
        else:
            weights = keras.ops.softmax(logits, axis=0)  # [S, B, H, W]

        output = keras.ops.sum(
            keras.ops.cast(values, "float32")
            * keras.ops.expand_dims(weights, axis=-1),
            axis=0,
        )  # [B, H, W, C]
        return keras.ops.cast(output, values.dtype)

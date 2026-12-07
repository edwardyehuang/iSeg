import keras

from iseg.utils import get_tensor_shape
from iseg.utils.op_utils import guard_all, safed_softmax
from iseg.utils.keras3_utils import _N


class MultiHeadSelfAttentionLayer(keras.Model):
    def __init__(
        self,
        filters=-1,
        num_heads=4,
        apply_linear=True,
        apply_scale=True,
        shared_qk_weights=True,
        shared_qk=False,
        trainable=True,
        use_dense_for_linear=False,
        dropout_rate=0.0,
        use_jit_compile=False,
        return_attention_map=False,
        name=None,
        dtype=None,
    ):
        super().__init__(trainable=trainable, name=_N(name), dtype=dtype)
        self.filters = filters
        self.num_heads = num_heads
        self.apply_linear = apply_linear
        self.apply_scale = apply_scale
        self.shared_qk_weights = shared_qk_weights
        self.shared_qk = shared_qk
        self.use_dense_for_linear = use_dense_for_linear
        self.use_jit_compile = use_jit_compile
        self.dropout_rate = dropout_rate
        self.return_attention_map = return_attention_map

    def build(self, input_shape):
        linear_func = (
            keras.layers.Dense if self.use_dense_for_linear else keras.layers.Conv2D
        )
        channels = input_shape[-1]
        qk_filters = channels if self.filters == -1 else self.filters
        q_initializer = keras.initializers.RandomUniform()
        k_initializer = (
            q_initializer
            if self.shared_qk_weights
            else keras.initializers.RandomUniform()
        )
        if self.apply_linear:
            self.query_conv = linear_func(
                qk_filters,
                (1, 1),
                kernel_initializer=q_initializer,
                trainable=self.trainable,
                name="query_conv",
            )
            if not self.shared_qk:
                self.key_conv = linear_func(
                    qk_filters,
                    (1, 1),
                    kernel_initializer=k_initializer,
                    trainable=self.trainable,
                    name="key_conv",
                )
            self.value_conv = linear_func(
                channels,
                (1, 1),
                trainable=self.trainable,
                name="value_conv",
            )
        self.dropout_layer = keras.layers.Dropout(
            self.dropout_rate,
            dtype=self.compute_dtype,
        )
        super().build(input_shape)

    def compute_attention_internal(
        self, query, key, value, attention_mask=None, training=None
    ):
        batch_size, height, width, _ = get_tensor_shape(query)
        query = guard_all(query, nan_value=keras.config.epsilon())
        key = guard_all(key, nan_value=keras.config.epsilon())

        query = keras.ops.reshape(
            query,
            (batch_size, -1, self.num_heads, query.shape[-1] // self.num_heads),
        )
        query = keras.ops.transpose(query, (0, 2, 1, 3))
        key = keras.ops.reshape(
            key,
            (batch_size, -1, self.num_heads, key.shape[-1] // self.num_heads),
        )
        key = keras.ops.transpose(key, (0, 2, 3, 1))
        value = keras.ops.reshape(
            value,
            (batch_size, -1, self.num_heads, value.shape[-1] // self.num_heads),
        )
        value = keras.ops.transpose(value, (0, 2, 1, 3))

        attention_map = keras.ops.matmul(query, key)
        attention_map = guard_all(attention_map, nan_value=keras.config.epsilon())
        if self.apply_scale:
            attention_map = attention_map / keras.ops.sqrt(
                keras.ops.cast(query.shape[-1], attention_map.dtype)
            )
        attention_map = safed_softmax(attention_map, mask=attention_mask)
        attention_map = self.dropout_layer(attention_map, training=training)
        attention_map = guard_all(attention_map, nan_value=keras.config.epsilon())
        attention_map = keras.ops.clip(
            attention_map,
            keras.config.epsilon(),
            1.0 - keras.config.epsilon(),
        )

        x = keras.ops.matmul(attention_map, value)
        x = keras.ops.transpose(x, (0, 2, 1, 3))
        x = keras.ops.reshape(
            x, (batch_size, height, width, x.shape[-1] * self.num_heads)
        )
        x = guard_all(x, nan_value=keras.config.epsilon())
        if self.return_attention_map:
            return x, attention_map
        return x

    def compute_attention(
        self, query, key, value, attention_mask=None, training=None
    ):
        return self.compute_attention_internal(
            query, key, value, attention_mask=attention_mask, training=training
        )

    def call(self, inputs, key=None, value=None, attention_mask=None, training=None):
        query = inputs
        if key is None:
            key = query
        if value is None:
            value = key

        if self.apply_linear:
            query = self.query_conv(query)
            if not self.shared_qk:
                key = self.key_conv(key)
            else:
                key = query
            value = self.value_conv(value)
        else:
            query = keras.ops.cast(query, self.compute_dtype)
            key = keras.ops.cast(key, self.compute_dtype)
            value = keras.ops.cast(value, self.compute_dtype)

        return self.compute_attention(
            query,
            key,
            value,
            attention_mask=attention_mask,
            training=training,
        )

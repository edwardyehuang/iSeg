import keras

from iseg.utils import get_tensor_shape
from iseg.utils.op_utils import replace_nan, replace_inf, replace_nan_or_inf, safed_softmax
from iseg.utils.keras3_utils import _N


class MultiHeadAxialAttentionLayer(keras.Model):
    def __init__(
        self,
        filters=-1,
        num_heads=4,
        apply_linear=True,
        apply_scale=True,
        shared_qk_weights=True,
        shared_qk=False,
        trainable=True,
        linear_func=keras.layers.Conv2D,
        name=None,
    ):
        super().__init__(trainable=trainable, name=_N(name))
        self.filters = filters
        self.num_heads = num_heads
        self.apply_linear = apply_linear
        self.apply_scale = apply_scale
        self.shared_qk_weights = shared_qk_weights
        self.shared_qk = shared_qk
        self.linear_func = linear_func

    def build(self, input_shape):
        channels = input_shape[-1]
        qk_filters = channels if self.filters == -1 else self.filters
        q_initializer = keras.initializers.GlorotUniform()
        k_initializer = (
            q_initializer
            if self.shared_qk_weights
            else keras.initializers.GlorotUniform()
        )
        if self.apply_linear:
            self.query_conv = self.linear_func(
                qk_filters,
                (1, 1),
                kernel_initializer=q_initializer,
                trainable=self.trainable,
                name="query_conv",
            )
            if not self.shared_qk:
                self.key_conv = self.linear_func(
                    qk_filters,
                    (1, 1),
                    kernel_initializer=k_initializer,
                    trainable=self.trainable,
                    name="key_conv",
                )
            self.value_conv = self.linear_func(
                channels,
                (1, 1),
                trainable=self.trainable,
                name="value_conv",
            )
        super().build(input_shape)

    def compute_attetnion(self, query, key, value, training=None):
        del training
        batch_size, height, width, _ = get_tensor_shape(value)
        query = replace_nan_or_inf(query, keras.config.epsilon())
        key = replace_nan_or_inf(key, keras.config.epsilon())

        v_query = keras.ops.reshape(
            query,
            (batch_size, height, width, self.num_heads, query.shape[-1] // self.num_heads),
        )
        v_query = keras.ops.transpose(v_query, (0, 3, 2, 1, 4))
        v_key = keras.ops.reshape(
            key,
            (batch_size, height, width, self.num_heads, key.shape[-1] // self.num_heads),
        )
        v_key = keras.ops.transpose(v_key, (0, 3, 2, 4, 1))
        v_attention_map = keras.ops.matmul(v_query, v_key)

        u_query = keras.ops.reshape(
            query,
            (batch_size, height, width, self.num_heads, query.shape[-1] // self.num_heads),
        )
        u_query = keras.ops.transpose(u_query, (0, 3, 1, 2, 4))
        u_key = keras.ops.reshape(
            key,
            (batch_size, height, width, self.num_heads, key.shape[-1] // self.num_heads),
        )
        u_key = keras.ops.transpose(u_key, (0, 3, 1, 4, 2))
        u_attention_map = keras.ops.matmul(u_query, u_key)

        v_attention_map = replace_inf(v_attention_map)
        u_attention_map = replace_inf(u_attention_map)
        if self.apply_scale:
            v_attention_map = v_attention_map / keras.ops.sqrt(
                keras.ops.cast(v_query.shape[-1], v_attention_map.dtype)
            )
            u_attention_map = u_attention_map / keras.ops.sqrt(
                keras.ops.cast(u_query.shape[-1], u_attention_map.dtype)
            )

        v_attention_map = safed_softmax(v_attention_map)
        u_attention_map = safed_softmax(u_attention_map)
        v_attention_map = replace_inf(replace_nan(v_attention_map, keras.config.epsilon()))
        u_attention_map = replace_inf(replace_nan(u_attention_map, keras.config.epsilon()))
        v_attention_map = keras.ops.clip(
            v_attention_map,
            keras.config.epsilon(),
            1.0 - keras.config.epsilon(),
        )
        u_attention_map = keras.ops.clip(
            u_attention_map,
            keras.config.epsilon(),
            1.0 - keras.config.epsilon(),
        )

        x = keras.ops.reshape(
            value,
            (batch_size, height, width, self.num_heads, value.shape[-1] // self.num_heads),
        )
        x = keras.ops.transpose(x, (0, 3, 2, 1, 4))
        x = keras.ops.matmul(v_attention_map, x)
        x = keras.ops.transpose(x, (0, 1, 3, 2, 4))
        x = keras.ops.matmul(u_attention_map, x)
        x = keras.ops.transpose(x, (0, 2, 3, 4, 1))
        x = keras.ops.reshape(
            x, (batch_size, height, width, x.shape[-2] * self.num_heads)
        )
        return replace_nan_or_inf(x, keras.config.epsilon())

    def call(self, inputs, training=None):
        x = inputs
        if self.apply_linear:
            query = self.query_conv(x)
            key = query if self.shared_qk else self.key_conv(x)
            x = self.value_conv(x)
        else:
            query = key = x
        return self.compute_attetnion(query, key, x, training=training)

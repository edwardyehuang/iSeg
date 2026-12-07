# ===================================================================
# MIT License
# Copyright (c) 2024 edwardyehuang (https://github.com/edwardyehuang)
# ===================================================================

import keras

from iseg.backbones.intern_image.utils import extract_qkv
from iseg.utils.slash_utils import replace_slash as _N


class CrossAttention(keras.Model):

    def __init__(
        self,
        filters=None,
        num_heads=8,
        use_qkv_bias=False,
        qk_scale=None,
        attention_dropout_rate=0.0,
        projection_dropout_rate=0.0,
        attention_head_filters=None,
        name=None,
    ):
        super().__init__(name=_N(name))
        self.filters = filters
        self.num_heads = num_heads
        self.use_qkv_bias = use_qkv_bias
        self.qk_scale = qk_scale
        self.attention_dropout_rate = attention_dropout_rate
        self.projection_dropout_rate = projection_dropout_rate
        self.attention_head_filters = attention_head_filters

    def build(self, input_shape):
        query_shape = input_shape[0] if isinstance(input_shape, (list, tuple)) and isinstance(input_shape[0], (list, tuple)) else input_shape
        input_channels = query_shape[-1]
        output_filters = self.filters or input_channels
        head_filters = self.attention_head_filters or input_channels // self.num_heads
        all_head_filters = head_filters * self.num_heads
        self.scale = self.qk_scale or head_filters ** -0.5
        self.head_filters = head_filters

        self.q = keras.layers.Dense(
            all_head_filters, use_bias=self.use_qkv_bias, name=_N(f"{self.name}/q")
        )
        self.k = keras.layers.Dense(
            all_head_filters, use_bias=self.use_qkv_bias, name=_N(f"{self.name}/k")
        )
        self.v = keras.layers.Dense(
            all_head_filters, use_bias=self.use_qkv_bias, name=_N(f"{self.name}/v")
        )
        self.attention_dropout = keras.layers.Dropout(
            self.attention_dropout_rate, name=_N(f"{self.name}/attention_dropout")
        )
        self.projection = keras.layers.Dense(output_filters, name=_N(f"{self.name}/projection"))
        self.projection_dropout = keras.layers.Dropout(
            self.projection_dropout_rate, name=_N(f"{self.name}/projection_dropout")
        )
        super().build(input_shape)

    def call(self, inputs, training=None):
        q, k, v = extract_qkv(inputs)
        query_height, query_width = q.shape[1:3]
        key_height, key_width = k.shape[1:3]
        value_height, value_width = v.shape[1:3]

        q = self.q(q)
        k = self.k(k)
        v = self.v(v)

        q = keras.ops.reshape(q, [-1, query_height * query_width, self.num_heads, self.head_filters])
        q = keras.ops.transpose(q, [0, 2, 1, 3])
        k = keras.ops.reshape(k, [-1, key_height * key_width, self.num_heads, self.head_filters])
        k = keras.ops.transpose(k, [0, 2, 3, 1])
        v = keras.ops.reshape(v, [-1, value_height * value_width, self.num_heads, self.head_filters])
        v = keras.ops.transpose(v, [0, 2, 1, 3])

        q = q * self.scale
        attention = keras.ops.matmul(q, k)
        attention = keras.ops.softmax(attention, axis=-1)
        attention = self.attention_dropout(attention, training=training)

        x = keras.ops.matmul(attention, v)
        x = keras.ops.transpose(x, [0, 2, 1, 3])
        x = keras.ops.reshape(x, [-1, query_height, query_width, self.num_heads * self.head_filters])
        x = self.projection(x)
        return self.projection_dropout(x, training=training)

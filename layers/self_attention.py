# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras

from iseg.utils.common import get_tensor_shape
from iseg.utils.attention_utils import *
from iseg.initializers.shared_initializers import SharedInitializer
from iseg.vis.vismanager import get_visualization_manager
from iseg.utils.keras3_utils import _N


class SelfAttention(keras.Model):
    def __init__(
        self,
        guided_filters=64,
        filters=512,
        shared_querykey_weights=False,
        shared_querykey=False,
        attention_dropout_rate=0,
        feature_dropout_rate=0,
        apply_scale=False,
        conv_function=keras.layers.Conv2D,
        use_out_projection=False,
        name=None,
    ):
        super().__init__(name=_N(name))
        self.guided_filters = guided_filters
        self.apply_scale = apply_scale
        self.use_out_projection = use_out_projection

        query_initializer = key_initializer = "glorot_uniform"
        if shared_querykey_weights:
            query_initializer = SharedInitializer(
                keras.initializers.GlorotUniform()
            )
            key_initializer = query_initializer

        self.query_conv = conv_function(
            guided_filters, 1, kernel_initializer=query_initializer, name="query_conv"
        )
        self.key_conv = (
            self.query_conv
            if shared_querykey
            else conv_function(
                guided_filters,
                1,
                kernel_initializer=key_initializer,
                name="key_conv",
            )
        )
        self.value_conv = conv_function(filters, 1, name="value_conv")
        self.vis_manager = get_visualization_manager()
        self.attention_dropout = keras.layers.Dropout(
            rate=attention_dropout_rate, name="attention_dropout"
        )
        self.feature_dropout = keras.layers.Dropout(
            rate=feature_dropout_rate, name="feature_dropout"
        )
        if self.use_out_projection:
            self.out_projection = conv_function(
                filters, 1, kernel_initializer="glorot_uniform", name="out_projection"
            )

    def call(self, inputs, training=None):
        batch_size, height, width, channels = get_tensor_shape(inputs)
        del channels
        query = self.query_conv(inputs)
        key = self.key_conv(inputs)
        value = self.value_conv(inputs)

        query = flatten_hw(query)
        key = transpose_hw_c(flatten_hw(key))
        attention = get_attention(query, key, apply_scale=self.apply_scale)
        if self.vis_manager.recording:
            self.vis_manager.easy_add(
                keras.ops.reshape(
                    attention, (-1, height, width, height, width)
                ),
                name="attention_map",
            )

        value = flatten_hw(value)
        attention = self.attention_dropout(attention, training=training)
        value = keras.ops.matmul(attention, value)
        value = keras.ops.reshape(
            value, (batch_size, height, width, value.shape[-1])
        )
        value = self.feature_dropout(value, training=training)
        if self.use_out_projection:
            value = self.out_projection(value)
        return value

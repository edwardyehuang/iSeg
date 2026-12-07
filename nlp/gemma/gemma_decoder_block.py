# Copyright 2024 The KerasNLP Authors
# Licensed under the Apache License, Version 2.0.

import keras

from iseg.nlp.gemma.gemma_attention import CachedGemmaAttention
from iseg.nlp.gemma.rms_normalization import RMSNormalization


class GemmaDecoderBlock(keras.layers.Layer):
    def __init__(
        self,
        hidden_dim,
        intermediate_dim,
        head_dim,
        num_query_heads,
        num_key_value_heads,
        layer_norm_epsilon=1e-6,
        dropout=0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.intermediate_dim = intermediate_dim
        self.hidden_dim = hidden_dim
        self.num_query_heads = num_query_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.layer_norm_epsilon = layer_norm_epsilon
        self.dropout = dropout
        self.pre_attention_norm = RMSNormalization(
            epsilon=layer_norm_epsilon, dtype=self.dtype_policy,
            name="pre_attention_norm",
        )
        self.attention = CachedGemmaAttention(
            head_dim=head_dim,
            num_query_heads=num_query_heads,
            num_key_value_heads=num_key_value_heads,
            dropout=dropout,
            dtype=self.dtype_policy,
            name="attention",
        )
        if dropout > 0:
            self.attention_dropout = keras.layers.Dropout(rate=dropout)
            self.feedforward_dropout = keras.layers.Dropout(rate=dropout)
        self.pre_ffw_norm = RMSNormalization(
            epsilon=layer_norm_epsilon, dtype=self.dtype_policy, name="pre_ffw_norm"
        )
        self.gating_ffw = keras.layers.EinsumDense(
            "btd,df->btf", output_shape=(None, intermediate_dim // 2),
            dtype=self.dtype_policy, name="ffw_gating",
        )
        self.gating_ffw_2 = keras.layers.EinsumDense(
            "btd,df->btf", output_shape=(None, intermediate_dim // 2),
            dtype=self.dtype_policy, name="ffw_gating_2",
        )
        self.ffw_linear = keras.layers.EinsumDense(
            "btf,fd->btd", output_shape=(None, hidden_dim),
            dtype=self.dtype_policy, name="ffw_linear",
        )

    def build(self, input_shape):
        self.pre_attention_norm.build(input_shape)
        self.attention.build(input_shape)
        self.pre_ffw_norm.build(input_shape)
        self.gating_ffw.build(input_shape)
        self.gating_ffw_2.build(input_shape)
        self.ffw_linear.build(self.gating_ffw.compute_output_shape(input_shape))
        self.built = True

    def compute_output_shape(self, input_shape):
        return input_shape

    def _compute_attention_mask(
        self, x, padding_mask, cache, cache_update_index
    ):
        output_length = keras.ops.shape(x)[1]
        input_length = (
            keras.ops.shape(cache)[2] if cache is not None else output_length
        )
        query_positions = keras.ops.arange(output_length)[:, None] + keras.ops.cast(
            cache_update_index, "int32"
        )
        key_positions = keras.ops.arange(input_length)[None, :]
        causal_mask = key_positions <= query_positions
        causal_mask = keras.ops.broadcast_to(
            causal_mask[None, :, :],
            (keras.ops.shape(x)[0], output_length, input_length),
        )
        if padding_mask is not None:
            padding_mask = keras.ops.cast(padding_mask, "bool")[:, None, :]
            causal_mask = keras.ops.logical_and(causal_mask, padding_mask)
        return causal_mask

    def call(
        self,
        x,
        padding_mask=None,
        cache=None,
        cache_update_index=0,
        training=False,
    ):
        normalized_x = self.pre_attention_norm(x)
        attention_mask = self._compute_attention_mask(
            normalized_x, padding_mask, cache, cache_update_index
        )
        attention = self.attention(
            normalized_x,
            attention_mask=attention_mask,
            cache=cache,
            cache_update_index=cache_update_index,
            training=training,
        )
        if cache is not None:
            attention, new_cache = attention
        if self.dropout:
            attention = self.attention_dropout(attention, training=training)
        attention_x = x + attention
        normalized_x = self.pre_ffw_norm(attention_x)
        x1 = self.gating_ffw(normalized_x)
        x2 = self.gating_ffw_2(normalized_x)
        x = keras.activations.gelu(x1, approximate=True) * x2
        x = self.ffw_linear(x)
        if self.dropout:
            x = self.feedforward_dropout(x, training=training)
        x = x + attention_x
        if cache is not None:
            return x, new_cache
        return x

    def get_config(self):
        return {
            **super().get_config(),
            "hidden_dim": self.hidden_dim,
            "intermediate_dim": self.intermediate_dim,
            "head_dim": self.head_dim,
            "num_query_heads": self.num_query_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "layer_norm_epsilon": self.layer_norm_epsilon,
            "dropout": self.dropout,
        }

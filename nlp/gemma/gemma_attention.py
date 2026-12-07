# Copyright 2024 The KerasNLP Authors
# Licensed under the Apache License, Version 2.0.

import math

import keras


class CachedGemmaAttention(keras.layers.Layer):
    """Grouped-query Gemma attention with a fixed-size decoding cache."""

    def __init__(
        self,
        head_dim,
        num_query_heads,
        num_key_value_heads,
        kernel_initializer="glorot_uniform",
        dropout=0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_query_heads = num_query_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.dropout = dropout
        self._kernel_initializer = keras.initializers.get(kernel_initializer)
        self.num_key_value_groups = num_query_heads // num_key_value_heads

    def build(self, inputs_shape):
        self.hidden_dim = inputs_shape[-1]
        self.query_dense = keras.layers.EinsumDense(
            "btd,ndh->btnh",
            output_shape=(None, self.num_query_heads, self.head_dim),
            kernel_initializer=self._kernel_initializer,
            dtype=self.dtype_policy,
            name="query",
        )
        self.query_dense.build(inputs_shape)
        self.key_dense = keras.layers.EinsumDense(
            "bsd,kdh->bskh",
            output_shape=(None, self.num_key_value_heads, self.head_dim),
            kernel_initializer=self._kernel_initializer,
            dtype=self.dtype_policy,
            name="key",
        )
        self.key_dense.build(inputs_shape)
        self.value_dense = keras.layers.EinsumDense(
            "bsd,kdh->bskh",
            output_shape=(None, self.num_key_value_heads, self.head_dim),
            kernel_initializer=self._kernel_initializer,
            dtype=self.dtype_policy,
            name="value",
        )
        self.value_dense.build(inputs_shape)
        self.dropout_layer = keras.layers.Dropout(
            rate=self.dropout, dtype=self.dtype_policy
        )
        self.output_dense = keras.layers.EinsumDense(
            "btnh,nhd->btd",
            output_shape=(None, self.hidden_dim),
            kernel_initializer=self._kernel_initializer,
            dtype=self.dtype_policy,
            name="attention_output",
        )
        self.output_dense.build(
            (None, None, self.num_query_heads, self.head_dim)
        )
        self.softmax = keras.layers.Softmax(dtype="float32")
        self.built = True

    def _apply_rope(self, x, positions):
        head_dim = x.shape[-1]
        freq_exponents = (
            keras.ops.arange(head_dim // 2, dtype="float32")
            * (2.0 / float(head_dim))
        )
        timescale = keras.ops.power(10000.0, freq_exponents)
        radians = (
            keras.ops.cast(positions, "float32")[:, None]
            / timescale[None, :]
        )[None, :, None, :]
        sin = keras.ops.sin(radians)
        cos = keras.ops.cos(radians)
        x1, x2 = keras.ops.split(x, 2, axis=-1)
        output = keras.ops.stack(
            [x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1
        )
        return keras.ops.cast(
            keras.ops.reshape(output, keras.ops.shape(x)), x.dtype
        )

    def _compute_attention(self, q, k, v, attention_mask, training=False):
        q = q * (1.0 / math.sqrt(self.head_dim))
        q_shape = keras.ops.shape(q)
        q = keras.ops.reshape(
            q,
            (
                q_shape[0],
                q_shape[1],
                self.num_key_value_heads,
                self.num_key_value_groups,
                self.head_dim,
            ),
        )
        attention_logits = keras.ops.einsum("btkgh,bskh->bkgts", q, k)
        attention_mask = attention_mask[:, None, None, :, :]
        original_dtype = attention_logits.dtype
        attention_softmax = self.softmax(attention_logits, mask=attention_mask)
        attention_softmax = keras.ops.cast(attention_softmax, original_dtype)
        if self.dropout:
            attention_softmax = self.dropout_layer(
                attention_softmax, training=training
            )
        results = keras.ops.einsum("bkgts,bskh->btkgh", attention_softmax, v)
        return keras.ops.reshape(
            results,
            (q_shape[0], q_shape[1], self.num_query_heads, self.head_dim),
        )

    def call(
        self,
        x,
        attention_mask=None,
        cache=None,
        cache_update_index=0,
        training=False,
    ):
        seq_len = keras.ops.shape(x)[1]
        positions = keras.ops.arange(seq_len) + keras.ops.cast(
            cache_update_index, "int32"
        )
        query = self._apply_rope(self.query_dense(x), positions)

        if cache is not None:
            key_update = self._apply_rope(self.key_dense(x), positions)
            value_update = self.value_dense(x)
            start = [0, cache_update_index, 0, 0]
            key = keras.ops.slice_update(cache[:, 0, ...], start, key_update)
            value = keras.ops.slice_update(cache[:, 1, ...], start, value_update)
            cache = keras.ops.stack((key, value), axis=1)
        else:
            key = self._apply_rope(self.key_dense(x), positions)
            value = self.value_dense(x)

        attention_vec = self._compute_attention(
            query, key, value, attention_mask, training=training
        )
        no_attended_tokens = keras.ops.all(
            keras.ops.equal(attention_mask, False), axis=-1, keepdims=True
        )[..., None]
        attention_vec = keras.ops.where(
            no_attended_tokens, keras.ops.zeros_like(attention_vec), attention_vec
        )
        attention_output = self.output_dense(attention_vec)
        if cache is not None:
            return attention_output, cache
        return attention_output

    def get_config(self):
        return {
            **super().get_config(),
            "head_dim": self.head_dim,
            "num_query_heads": self.num_query_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "kernel_initializer": keras.initializers.serialize(
                self._kernel_initializer
            ),
            "dropout": self.dropout,
        }

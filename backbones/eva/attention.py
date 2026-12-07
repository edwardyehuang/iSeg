# ====================================================================
# MIT License
# Copyright (c) 2024 edwardyehuang (https://github.com/edwardyehuang)
# ====================================================================

import keras

from iseg.backbones.eva.rotar_embedding_cat import apply_rot_embed_cat
from iseg.utils.slash_utils import replace_slash as _N

LAYER_NORM_EPSILON = 1e-6


def _tensor_shape(x):
    shape = list(x.shape)
    dynamic_shape = keras.ops.shape(x)
    for index, size in enumerate(shape):
        if size is None:
            shape[index] = dynamic_shape[index]
    return shape


def _replace_nan_or_inf(x, nan_value=0.0):
    x = keras.ops.where(
        keras.ops.isnan(x),
        keras.ops.ones_like(x) * nan_value,
        x,
    )
    inf_to_zero = keras.ops.where(
        keras.ops.isinf(x),
        keras.ops.zeros_like(x),
        x,
    )
    max_value = keras.ops.max(inf_to_zero)
    min_value = keras.ops.min(inf_to_zero)
    return keras.ops.clip(x, min_value, max_value)


def _safed_softmax(x):
    if x.dtype == "float16":
        return keras.ops.cast(keras.ops.softmax(keras.ops.cast(x, "float32")), x.dtype)
    return keras.ops.softmax(x)


class EvaAttention(keras.Model):
    def __init__(
        self,
        num_heads=8,
        qkv_bias=True,
        qkv_fused=True,
        attention_dropout_rate=0.0,
        projection_dropout_rate=0.0,
        attention_head_filters=None,
        use_norm=True,
        class_token_size=1,
        trainable=True,
        name=None,
    ):
        super().__init__(trainable=trainable, name=_N(name))

        self.num_heads = num_heads
        self.qkv_bias = qkv_bias
        self.qkv_fused = qkv_fused
        self.attention_dropout_rate = attention_dropout_rate
        self.projection_dropout_rate = projection_dropout_rate
        self.attention_head_filters = attention_head_filters
        self.use_norm = use_norm
        self.class_token_size = class_token_size

    def build(self, input_shape):
        input_channels = input_shape[-1]
        head_filters = input_channels // self.num_heads
        if self.attention_head_filters is not None:
            head_filters = self.attention_head_filters
        all_head_filters = head_filters * self.num_heads
        self.attention_scale = head_filters ** -0.5

        if self.qkv_fused:
            self.qkv = keras.layers.Dense(
                all_head_filters * 3,
                use_bias=False,
                name=_N(f"{self.name}/qkv"),
            )
            self.q_bias = self.add_weight(
                name="q_bias",
                shape=[all_head_filters],
                initializer=keras.initializers.Zeros(),
                trainable=True,
            )
            self.v_bias = self.add_weight(
                name="v_bias",
                shape=[all_head_filters],
                initializer=keras.initializers.Zeros(),
                trainable=True,
            )
        else:
            self.q_proj = keras.layers.Dense(
                all_head_filters,
                use_bias=self.qkv_bias,
                name=_N(f"{self.name}/q_proj"),
            )
            self.k_proj = keras.layers.Dense(
                all_head_filters,
                use_bias=False,
                name=_N(f"{self.name}/k_proj"),
            )
            self.v_proj = keras.layers.Dense(
                all_head_filters,
                use_bias=self.qkv_bias,
                name=_N(f"{self.name}/v_proj"),
            )

        self.attention_dropout = keras.layers.Dropout(
            self.attention_dropout_rate,
            name="attention_dropout",
        )
        self.norm = (
            keras.layers.LayerNormalization(
                epsilon=LAYER_NORM_EPSILON,
                name=_N(f"{self.name}/norm"),
            )
            if self.use_norm
            else None
        )
        self.projection_dropout = keras.layers.Dropout(
            self.projection_dropout_rate,
            name="projection_dropout",
        )
        self.projection = keras.layers.Dense(
            input_channels,
            use_bias=True,
            name=_N(f"{self.name}/proj"),
        )
        super().build(input_shape)

    def call(self, inputs, rope=None, training=None):
        batch_size, hw, channels = _tensor_shape(inputs)

        if self.qkv_fused:
            qkv = self.qkv(inputs)
            qkv_bias = keras.ops.concatenate(
                [
                    keras.ops.cast(self.q_bias, qkv.dtype),
                    keras.ops.zeros_like(keras.ops.cast(self.q_bias, qkv.dtype)),
                    keras.ops.cast(self.v_bias, qkv.dtype),
                ],
                axis=0,
            )
            qkv = qkv + qkv_bias
            head_filters = qkv.shape[-1] // (self.num_heads * 3)
            qkv = keras.ops.reshape(
                qkv,
                [batch_size, hw, 3, self.num_heads, head_filters],
            )
            qkv = keras.ops.transpose(qkv, [2, 0, 3, 1, 4])
            q, k, v = qkv[0], qkv[1], qkv[2]
        else:
            q = self.q_proj(inputs)
            k = self.k_proj(inputs)
            v = self.v_proj(inputs)
            q = keras.ops.reshape(
                q,
                [batch_size, hw, self.num_heads, q.shape[-1] // self.num_heads],
            )
            k = keras.ops.reshape(
                k,
                [batch_size, hw, self.num_heads, k.shape[-1] // self.num_heads],
            )
            v = keras.ops.reshape(
                v,
                [batch_size, hw, self.num_heads, v.shape[-1] // self.num_heads],
            )
            q = keras.ops.transpose(q, [0, 2, 1, 3])
            k = keras.ops.transpose(k, [0, 2, 1, 3])
            v = keras.ops.transpose(v, [0, 2, 1, 3])

        epsilon = keras.backend.epsilon()
        q = _replace_nan_or_inf(q, epsilon)
        k = _replace_nan_or_inf(k, epsilon)
        v = _replace_nan_or_inf(v, epsilon)

        if rope is not None:
            q0 = q[:, :, : self.class_token_size, :]
            q1 = apply_rot_embed_cat(q[:, :, self.class_token_size :, :], rope)
            q = keras.ops.concatenate([q0, q1], axis=2)
            k0 = k[:, :, : self.class_token_size, :]
            k1 = apply_rot_embed_cat(k[:, :, self.class_token_size :, :], rope)
            k = keras.ops.concatenate([k0, k1], axis=2)

        q = q * self.attention_scale
        k = keras.ops.transpose(k, [0, 1, 3, 2])
        attention = keras.ops.matmul(q, k)
        attention = _replace_nan_or_inf(attention, epsilon)
        attention = _safed_softmax(attention)
        attention = _replace_nan_or_inf(attention, epsilon)
        attention = self.attention_dropout(attention, training=training)

        y = keras.ops.matmul(attention, v)
        y = _replace_nan_or_inf(y, epsilon)
        y = keras.ops.transpose(y, [0, 2, 1, 3])
        y = keras.ops.reshape(y, [batch_size, hw, channels])
        if self.norm is not None:
            y = self.norm(y)
        y = self.projection(y)
        y = self.projection_dropout(y, training=training)
        return _replace_nan_or_inf(y, epsilon)

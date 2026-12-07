import math

import keras

from iseg.nlp.minimind3.minimind3_config import MiniMind3Config


class MiniMind3RMSNorm(keras.layers.Layer):
    """RMSNorm using the scale directly, initialized to one."""

    def __init__(self, epsilon=1e-6, **kwargs):
        super().__init__(**kwargs)
        self.epsilon = epsilon

    def build(self, input_shape):
        self.scale_weight = self.add_weight(
            name="weight",
            shape=(input_shape[-1],),
            initializer="ones",
            trainable=True,
        )
        self.built = True

    def call(self, x):
        x_float = keras.ops.cast(x, "float32")
        variance = keras.ops.mean(
            keras.ops.square(x_float), axis=-1, keepdims=True
        )
        normed = x_float * keras.ops.rsqrt(variance + self.epsilon)
        normed = normed * keras.ops.cast(self.scale_weight, "float32")
        return keras.ops.cast(normed, x.dtype)

    def get_config(self):
        return {**super().get_config(), "epsilon": self.epsilon}


def apply_rotary_pos_emb(x, positions, rope_theta):
    """Apply rotate-half rotary embeddings to `[batch, time, heads, dim]`."""
    head_dim = x.shape[-1]
    if head_dim is None or head_dim % 2:
        raise ValueError("RoPE requires a static, even head dimension.")

    freq_exponents = (
        keras.ops.arange(0, head_dim, 2, dtype="float32") / float(head_dim)
    )
    inv_freq = 1.0 / keras.ops.power(float(rope_theta), freq_exponents)
    positions = keras.ops.cast(positions, "float32")
    freqs = positions[:, None] * inv_freq[None, :]
    cos = keras.ops.cos(freqs)[None, :, None, :]
    sin = keras.ops.sin(freqs)[None, :, None, :]

    x1, x2 = keras.ops.split(x, 2, axis=-1)
    output = keras.ops.concatenate(
        [x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1
    )
    return keras.ops.cast(output, x.dtype)


class MiniMind3Attention(keras.layers.Layer):
    """Grouped-query attention with per-head q/k RMSNorm and KV caching."""

    def __init__(self, config: MiniMind3Config, **kwargs):
        super().__init__(**kwargs)
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.n_rep = self.num_heads // self.num_kv_heads
        self.rope_theta = config.rope_theta
        self.hidden_dim = config.hidden_size

        self.q_proj = keras.layers.Dense(
            self.num_heads * self.head_dim, use_bias=False, name="q_proj"
        )
        self.k_proj = keras.layers.Dense(
            self.num_kv_heads * self.head_dim, use_bias=False, name="k_proj"
        )
        self.v_proj = keras.layers.Dense(
            self.num_kv_heads * self.head_dim, use_bias=False, name="v_proj"
        )
        self.o_proj = keras.layers.Dense(
            self.hidden_dim, use_bias=False, name="o_proj"
        )
        self.q_norm = MiniMind3RMSNorm(epsilon=config.rms_norm_eps, name="q_norm")
        self.k_norm = MiniMind3RMSNorm(epsilon=config.rms_norm_eps, name="k_norm")

    def call(self, x, cache=None, start_pos=0):
        batch_size = keras.ops.shape(x)[0]
        seq_len = keras.ops.shape(x)[1]

        query = self.q_proj(x)
        key = self.k_proj(x)
        value = self.v_proj(x)

        query = keras.ops.reshape(
            query, (batch_size, seq_len, self.num_heads, self.head_dim)
        )
        key = keras.ops.reshape(
            key, (batch_size, seq_len, self.num_kv_heads, self.head_dim)
        )
        value = keras.ops.reshape(
            value, (batch_size, seq_len, self.num_kv_heads, self.head_dim)
        )

        query = self.q_norm(query)
        key = self.k_norm(key)

        positions = keras.ops.arange(seq_len, dtype="float32") + keras.ops.cast(
            start_pos, "float32"
        )
        query = apply_rotary_pos_emb(query, positions, self.rope_theta)
        key = apply_rotary_pos_emb(key, positions, self.rope_theta)

        if cache is not None:
            key = keras.ops.concatenate([cache[0], key], axis=1)
            value = keras.ops.concatenate([cache[1], value], axis=1)
        new_cache = (key, value)
        kv_len = keras.ops.shape(key)[1]

        key = keras.ops.repeat(key, self.n_rep, axis=2)
        value = keras.ops.repeat(value, self.n_rep, axis=2)
        query = keras.ops.transpose(query, (0, 2, 1, 3))
        key = keras.ops.transpose(key, (0, 2, 1, 3))
        value = keras.ops.transpose(value, (0, 2, 1, 3))

        scores = keras.ops.matmul(query, keras.ops.transpose(key, (0, 1, 3, 2)))
        scores = scores / math.sqrt(float(self.head_dim))
        query_positions = (
            keras.ops.arange(seq_len)[:, None] + keras.ops.cast(start_pos, "int32")
        )
        key_positions = keras.ops.arange(kv_len)[None, :]
        causal_mask = key_positions <= query_positions
        scores = keras.ops.where(
            causal_mask[None, None, :, :],
            scores,
            keras.ops.cast(-1e30, scores.dtype),
        )

        probs = keras.ops.softmax(keras.ops.cast(scores, "float32"), axis=-1)
        probs = keras.ops.cast(probs, value.dtype)
        output = keras.ops.matmul(probs, value)
        output = keras.ops.transpose(output, (0, 2, 1, 3))
        output = keras.ops.reshape(
            output, (batch_size, seq_len, self.num_heads * self.head_dim)
        )
        return self.o_proj(output), new_cache


class MiniMind3MLP(keras.layers.Layer):
    def __init__(self, config: MiniMind3Config, **kwargs):
        super().__init__(**kwargs)
        self.gate_proj = keras.layers.Dense(
            config.intermediate_size, use_bias=False, name="gate_proj"
        )
        self.up_proj = keras.layers.Dense(
            config.intermediate_size, use_bias=False, name="up_proj"
        )
        self.down_proj = keras.layers.Dense(
            config.hidden_size, use_bias=False, name="down_proj"
        )

    def call(self, x):
        gated = keras.activations.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.down_proj(gated)


class MiniMind3DecoderBlock(keras.layers.Layer):
    def __init__(self, config: MiniMind3Config, **kwargs):
        super().__init__(**kwargs)
        self.input_layernorm = MiniMind3RMSNorm(
            epsilon=config.rms_norm_eps, name="input_layernorm"
        )
        self.self_attn = MiniMind3Attention(config, name="self_attn")
        self.post_attention_layernorm = MiniMind3RMSNorm(
            epsilon=config.rms_norm_eps, name="post_attention_layernorm"
        )
        self.mlp = MiniMind3MLP(config, name="mlp")

    def call(self, x, cache=None, start_pos=0):
        attn_output, new_cache = self.self_attn(
            self.input_layernorm(x), cache=cache, start_pos=start_pos
        )
        x = x + attn_output
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, new_cache

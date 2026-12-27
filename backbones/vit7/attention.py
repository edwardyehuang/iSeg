import keras

from iseg.backbones.vit7.rope import apply_rope
from iseg.utils.slash_utils import replace_slash as _N


def _shape(x):
    static = list(x.shape)
    dynamic = keras.ops.shape(x)
    return [dynamic[i] if size is None else size for i, size in enumerate(static)]


class SelfAttention(keras.Model):
    def __init__(
        self,
        dim,
        num_heads,
        qkv_bias=False,
        proj_bias=True,
        attn_drop=0.0,
        proj_drop=0.0,
        name=None,
    ):
        super().__init__(name=_N(name))
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv_bias = qkv_bias
        self.proj_bias = proj_bias
        self.attn_drop = attn_drop
        self.proj_drop = proj_drop

    def build(self, input_shape):
        self.qkv = keras.layers.Dense(
            self.dim * 3,
            use_bias=self.qkv_bias,
            kernel_initializer=keras.initializers.TruncatedNormal(stddev=0.02),
            name="qkv",
        )
        self.attn_dropout = keras.layers.Dropout(self.attn_drop)
        self.proj = keras.layers.Dense(
            self.dim,
            use_bias=self.proj_bias,
            kernel_initializer=keras.initializers.TruncatedNormal(stddev=0.02),
            name="proj",
        )
        self.proj_dropout = keras.layers.Dropout(self.proj_drop)
        super().build(input_shape)

    def _apply_rope(self, query, key, rope):
        if rope is None:
            return query, key
        sin, cos = rope
        query_dtype = query.dtype
        key_dtype = key.dtype
        query = keras.ops.cast(query, sin.dtype)
        key = keras.ops.cast(key, cos.dtype)
        prefix = query.shape[-2] - sin.shape[-2]
        query_prefix = query[:, :, :prefix, :]
        key_prefix = key[:, :, :prefix, :]
        query = apply_rope(query[:, :, prefix:, :], sin, cos)
        key = apply_rope(key[:, :, prefix:, :], sin, cos)
        query = keras.ops.concatenate([query_prefix, query], axis=2)
        key = keras.ops.concatenate([key_prefix, key], axis=2)
        return keras.ops.cast(query, query_dtype), keras.ops.cast(key, key_dtype)

    def call(self, inputs, rope=None, training=None):
        batch_size, num_tokens, channels = _shape(inputs)
        qkv = self.qkv(inputs)
        qkv = keras.ops.reshape(
            qkv, (batch_size, num_tokens, 3, self.num_heads, self.head_dim)
        )
        qkv = keras.ops.transpose(qkv, (2, 0, 3, 1, 4))
        query, key, value = qkv[0], qkv[1], qkv[2]
        query, key = self._apply_rope(query, key, rope)

        scores = keras.ops.matmul(query, keras.ops.transpose(key, (0, 1, 3, 2)))
        scores = scores * self.scale
        probs = keras.ops.softmax(keras.ops.cast(scores, "float32"), axis=-1)
        probs = keras.ops.cast(probs, value.dtype)
        probs = self.attn_dropout(probs, training=training)
        output = keras.ops.matmul(probs, value)
        output = keras.ops.transpose(output, (0, 2, 1, 3))
        output = keras.ops.reshape(output, (batch_size, num_tokens, channels))
        return self.proj_dropout(self.proj(output), training=training)

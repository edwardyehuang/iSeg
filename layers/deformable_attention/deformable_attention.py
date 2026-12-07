# ===================================================================
# MIT License
# Copyright (c) 2026 edwardyehuang (https://github.com/edwardyehuang)
# ===================================================================

import math

import keras

from iseg.utils.op_utils import safed_softmax


def _offset_bias_value(num_heads, num_points):
    values = []
    for head in range(num_heads):
        theta = 2.0 * math.pi * head / num_heads
        dy, dx = math.sin(theta), math.cos(theta)
        scale = max(abs(dy), abs(dx))
        dy, dx = dy / scale, dx / scale
        for point in range(num_points):
            values.extend([dy * (point + 1), dx * (point + 1)])
    return values


def deformable_attention_core(value, offsets, attn_weights, num_heads):
    """Sample and aggregate a single-scale NHWC deformable attention map."""
    bs, hv, wv, channels = value.shape
    hq, wq = offsets.shape[1:3]
    if any(dim is None for dim in (bs, hv, wv, channels, hq, wq)):
        raise ValueError("deformable_attention_core requires static shapes")
    if channels % num_heads != 0:
        raise ValueError("value channels must be divisible by num_heads")
    head_channels = channels // num_heads
    compute_dtype = "float64" if value.dtype == "float64" else "float32"
    offsets = keras.ops.cast(offsets, compute_dtype)
    attn_weights = keras.ops.cast(attn_weights, compute_dtype)

    qy = keras.ops.arange(hq, dtype=compute_dtype)
    qx = keras.ops.arange(wq, dtype=compute_dtype)
    y_pos = qy[None, :, None, None, None] + offsets[..., 0]
    x_pos = qx[None, None, :, None, None] + offsets[..., 1]
    ix0 = keras.ops.floor(x_pos)
    iy0 = keras.ops.floor(y_pos)
    ix1 = ix0 + 1.0
    iy1 = iy0 + 1.0
    lx = x_pos - ix0
    ly = y_pos - iy0
    hx = 1.0 - lx
    hy = 1.0 - ly
    hv_f = keras.ops.cast(hv, compute_dtype)
    wv_f = keras.ops.cast(wv, compute_dtype)

    ix0_ok = (ix0 >= 0.0) & (ix0 < wv_f)
    ix1_ok = (ix1 >= 0.0) & (ix1 < wv_f)
    iy0_ok = (iy0 >= 0.0) & (iy0 < hv_f)
    iy1_ok = (iy1 >= 0.0) & (iy1 < hv_f)
    corner_ok = [
        iy0_ok & ix0_ok,
        iy0_ok & ix1_ok,
        iy1_ok & ix0_ok,
        iy1_ok & ix1_ok,
    ]
    weights = [
        attn_weights * (hy * hx * keras.ops.cast(corner_ok[0], compute_dtype)),
        attn_weights * (hy * lx * keras.ops.cast(corner_ok[1], compute_dtype)),
        attn_weights * (ly * hx * keras.ops.cast(corner_ok[2], compute_dtype)),
        attn_weights * (ly * lx * keras.ops.cast(corner_ok[3], compute_dtype)),
    ]

    def flat_index(ix, iy):
        ix = keras.ops.cast(keras.ops.clip(ix, 0.0, wv_f - 1.0), "int32")
        iy = keras.ops.cast(keras.ops.clip(iy, 0.0, hv_f - 1.0), "int32")
        return iy * wv + ix

    indices = [
        flat_index(ix0, iy0),
        flat_index(ix1, iy0),
        flat_index(ix0, iy1),
        flat_index(ix1, iy1),
    ]
    head_index = keras.ops.arange(num_heads, dtype="int32")[
        None, None, None, :, None
    ]
    batch_index = keras.ops.arange(bs, dtype="int32")[
        :, None, None, None, None
    ] * (hv * wv * num_heads)
    value_flat = keras.ops.reshape(
        value, [bs * hv * wv * num_heads, head_channels]
    )
    output = keras.ops.zeros(
        [bs, hq, wq, num_heads, head_channels], dtype=value.dtype
    )
    for corner in range(4):
        index = indices[corner] * num_heads + head_index + batch_index
        gathered = keras.ops.take(value_flat, index, axis=0)
        weight = keras.ops.cast(weights[corner], gathered.dtype)
        output = output + keras.ops.sum(gathered * weight[..., None], axis=-2)
    return keras.ops.reshape(output, [bs, hq, wq, channels])


class DeformableAttention(keras.layers.Layer):
    def __init__(
        self,
        filters=-1,
        num_heads=8,
        num_points=4,
        apply_linear=True,
        apply_output_projection=True,
        dropout_rate=0.0,
        use_jit_compile=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.filters = filters
        self.num_heads = num_heads
        self.num_points = num_points
        self.apply_linear = apply_linear
        self.apply_output_projection = apply_output_projection
        self.dropout_rate = dropout_rate
        self.use_jit_compile = use_jit_compile

    def build(self, input_shape):
        query_shape, value_shape = self._unpack_input_shapes(input_shape)
        query_channels = query_shape[-1]
        value_channels = value_shape[-1]
        if query_channels is None or value_channels is None:
            raise ValueError("DeformableAttention requires known channel dimensions")
        value_filters = query_channels if self.filters == -1 else self.filters
        if value_filters % self.num_heads != 0:
            raise ValueError(
                f"filters ({value_filters}) must be divisible by num_heads ({self.num_heads})"
            )
        if not self.apply_linear and value_channels != value_filters:
            raise ValueError(
                f"apply_linear=False requires value channels ({value_channels}) "
                f"to equal filters ({value_filters})"
            )
        self.value_filters = value_filters

        if self.apply_linear:
            self.value_proj_kernel = self.add_weight(
                name="value_proj_kernel",
                shape=(value_channels, value_filters),
                initializer="glorot_uniform",
                trainable=True,
                dtype="float32",
            )
            self.value_proj_bias = self.add_weight(
                name="value_proj_bias",
                shape=(value_filters,),
                initializer="zeros",
                trainable=True,
                dtype="float32",
            )
        self.offset_kernel = self.add_weight(
            name="offset_kernel",
            shape=(query_channels, self.num_heads * self.num_points * 2),
            initializer="zeros",
            trainable=True,
            dtype="float32",
        )
        self.offset_bias = self.add_weight(
            name="offset_bias",
            shape=(self.num_heads * self.num_points * 2,),
            initializer=keras.initializers.Constant(
                _offset_bias_value(self.num_heads, self.num_points)
            ),
            trainable=True,
            dtype="float32",
        )
        self.attn_kernel = self.add_weight(
            name="attn_kernel",
            shape=(query_channels, self.num_heads * self.num_points),
            initializer="zeros",
            trainable=True,
            dtype="float32",
        )
        self.attn_bias = self.add_weight(
            name="attn_bias",
            shape=(self.num_heads * self.num_points,),
            initializer="zeros",
            trainable=True,
            dtype="float32",
        )
        if self.apply_output_projection:
            self.output_proj_kernel = self.add_weight(
                name="output_proj_kernel",
                shape=(value_filters, value_filters),
                initializer="glorot_uniform",
                trainable=True,
                dtype="float32",
            )
            self.output_proj_bias = self.add_weight(
                name="output_proj_bias",
                shape=(value_filters,),
                initializer="zeros",
                trainable=True,
                dtype="float32",
            )
        self.dropout_layer = keras.layers.Dropout(self.dropout_rate)
        super().build(input_shape)

    @staticmethod
    def _unpack_input_shapes(input_shape):
        if (
            isinstance(input_shape, (list, tuple))
            and len(input_shape) == 2
            and isinstance(input_shape[0], (list, tuple))
        ):
            return input_shape[0], input_shape[1]
        return input_shape, input_shape

    @staticmethod
    def _linear(x, kernel, bias=None):
        output_shape = tuple(x.shape[:-1]) + (kernel.shape[-1],)
        x = keras.ops.reshape(x, [-1, x.shape[-1]])
        x = keras.ops.matmul(x, keras.ops.cast(kernel, x.dtype))
        if bias is not None:
            x = x + keras.ops.cast(bias, x.dtype)
        return keras.ops.reshape(x, output_shape)

    def _forward(self, query, value, training=None):
        bs, hq, wq, _ = query.shape
        if self.apply_linear:
            value = self._linear(value, self.value_proj_kernel, self.value_proj_bias)
        offsets = self._linear(query, self.offset_kernel, self.offset_bias)
        offsets = keras.ops.reshape(
            offsets,
            [bs, hq, wq, self.num_heads, self.num_points, 2],
        )
        attn_logits = self._linear(query, self.attn_kernel, self.attn_bias)
        attn_logits = keras.ops.reshape(
            attn_logits,
            [bs, hq, wq, self.num_heads, self.num_points],
        )
        attn_weights = safed_softmax(attn_logits)
        attn_weights = self.dropout_layer(attn_weights, training=training)
        output = deformable_attention_core(
            value, offsets, attn_weights, self.num_heads
        )
        if self.apply_output_projection:
            output = self._linear(
                output, self.output_proj_kernel, self.output_proj_bias
            )
        return output

    def call(self, inputs, training=None):
        if isinstance(inputs, (list, tuple)):
            query, value = tuple(inputs)
        else:
            query = value = inputs
        return self._forward(query, value, training=training)

    def compute_output_shape(self, input_shape):
        query_shape, _ = self._unpack_input_shapes(input_shape)
        out_channels = query_shape[-1] if self.filters == -1 else self.filters
        return tuple(query_shape[:-1]) + (out_channels,)

    def get_config(self):
        config = {
            "filters": self.filters,
            "num_heads": self.num_heads,
            "num_points": self.num_points,
            "apply_linear": self.apply_linear,
            "apply_output_projection": self.apply_output_projection,
            "dropout_rate": self.dropout_rate,
            "use_jit_compile": self.use_jit_compile,
        }
        return {**super().get_config(), **config}

# ===================================================================
# MIT License
# Copyright (c) 2024 edwardyehuang (https://github.com/edwardyehuang)
# ===================================================================

import keras

from iseg.utils.value_utils import values_to_tuple_2d


def _pad_2d_from(kernel_size, dilation):
    return (
        (dilation[0] * (kernel_size[0] - 1)) // 2,
        (dilation[1] * (kernel_size[1] - 1)) // 2,
    )


def _output_hw(length, kernel, stride, pad, dilation):
    return (length + 2 * pad - dilation * (kernel - 1) - 1) // stride + 1


def dcnv4_core(
    value,
    offset_mask,
    kernel_size=(3, 3),
    stride=(1, 1),
    pad=(1, 1),
    dilation=(1, 1),
    group=4,
    offset_scale=1.0,
    remove_center=False,
):
    """Aggregate [B, H, W, C] values at learned deformable locations."""
    kh, kw = kernel_size
    sh, sw = stride
    ph, pw = pad
    dh, dw = dilation
    center_h, center_w = kh // 2, kw // 2
    points = [
        (i, j)
        for i in range(kw)
        for j in range(kh)
        if not (remove_center and i == center_w and j == center_h)
    ]
    num_points = len(points)

    bs, height, width, channels = value.shape
    hout, wout = offset_mask.shape[1:3]
    if any(dim is None for dim in (bs, height, width, channels, hout, wout)):
        raise ValueError("dcnv4_core requires static input and offset shapes")
    if channels % group != 0:
        raise ValueError("value channels must be divisible by group")
    group_channels = channels // group
    compute_dtype = "float64" if value.dtype == "float64" else "float32"

    offset_mask = offset_mask[..., : group * num_points * 3]
    offset_mask = keras.ops.cast(offset_mask, compute_dtype)
    offset_mask = keras.ops.reshape(
        offset_mask, [bs, hout, wout, group, 3 * num_points]
    )
    offsets = keras.ops.reshape(
        offset_mask[..., : 2 * num_points],
        [bs, hout, wout, group, num_points, 2],
    )
    mask = offset_mask[..., 2 * num_points :]
    off_x = offsets[..., 0] * offset_scale
    off_y = offsets[..., 1] * offset_scale

    center_off_h = (dh * (kh - 1)) // 2
    center_off_w = (dw * (kw - 1)) // 2
    point_dx = keras.ops.convert_to_tensor(
        [(i * dw - center_off_w) * offset_scale for (i, _) in points],
        dtype=compute_dtype,
    )
    point_dy = keras.ops.convert_to_tensor(
        [(j * dh - center_off_h) * offset_scale for (_, j) in points],
        dtype=compute_dtype,
    )
    qx = keras.ops.arange(wout, dtype=compute_dtype)
    qy = keras.ops.arange(hout, dtype=compute_dtype)
    base_x = (center_off_w - pw) + qx * sw
    base_y = (center_off_h - ph) + qy * sh
    base_x = base_x[:, None] + point_dx[None, :]
    base_y = base_y[:, None] + point_dy[None, :]
    x_pos = base_x[None, None, :, None, :] + off_x
    y_pos = base_y[None, :, None, None, :] + off_y

    ix0 = keras.ops.floor(x_pos)
    iy0 = keras.ops.floor(y_pos)
    ix1 = ix0 + 1.0
    iy1 = iy0 + 1.0
    lx = x_pos - ix0
    ly = y_pos - iy0
    hx = 1.0 - lx
    hy = 1.0 - ly
    height_f = keras.ops.cast(height, compute_dtype)
    width_f = keras.ops.cast(width, compute_dtype)

    point_ok = (
        (x_pos > -1.0)
        & (x_pos < width_f)
        & (y_pos > -1.0)
        & (y_pos < height_f)
    )
    point_ok = keras.ops.cast(point_ok, compute_dtype)
    corner_ok = [
        (ix0 >= 0.0) & (iy0 >= 0.0),
        (ix1 < width_f) & (iy0 >= 0.0),
        (ix0 >= 0.0) & (iy1 < height_f),
        (ix1 < width_f) & (iy1 < height_f),
    ]
    base_weight = mask * point_ok
    weights = [
        base_weight * (hy * hx * keras.ops.cast(corner_ok[0], compute_dtype)),
        base_weight * (hy * lx * keras.ops.cast(corner_ok[1], compute_dtype)),
        base_weight * (ly * hx * keras.ops.cast(corner_ok[2], compute_dtype)),
        base_weight * (ly * lx * keras.ops.cast(corner_ok[3], compute_dtype)),
    ]

    def flat_index(ix, iy):
        ix = keras.ops.cast(
            keras.ops.clip(ix, 0.0, width_f - 1.0), "int32"
        )
        iy = keras.ops.cast(
            keras.ops.clip(iy, 0.0, height_f - 1.0), "int32"
        )
        return iy * width + ix

    indices = [
        flat_index(ix0, iy0),
        flat_index(ix1, iy0),
        flat_index(ix0, iy1),
        flat_index(ix1, iy1),
    ]
    group_index = keras.ops.arange(group, dtype="int32")[None, None, None, :, None]
    batch_index = keras.ops.arange(bs, dtype="int32")[
        :, None, None, None, None
    ] * (height * width * group)
    value_flat = keras.ops.reshape(
        value, [bs * height * width * group, group_channels]
    )
    output = keras.ops.zeros(
        [bs, hout, wout, group, group_channels], dtype=value.dtype
    )
    for corner in range(4):
        index = indices[corner] * group + group_index + batch_index
        gathered = keras.ops.take(value_flat, index, axis=0)
        weight = keras.ops.cast(weights[corner], gathered.dtype)
        output = output + keras.ops.sum(
            gathered * weight[..., None], axis=-2
        )
    return keras.ops.reshape(output, [bs, hout, wout, channels])


class DCNv4_Base(keras.layers.Layer):
    def __init__(
        self,
        kernel_size=3,
        group=4,
        stride=1,
        pad=None,
        dilation=1,
        offset_scale=1.0,
        dw_kernel_size=None,
        center_feature_scale=False,
        remove_center=False,
        output_bias=True,
        without_pointwise=False,
        use_custom_offset=False,
        use_jit_compile=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.kernel_size = values_to_tuple_2d(kernel_size)
        self.group = group
        self.stride = values_to_tuple_2d(stride)
        self.dilation = values_to_tuple_2d(dilation)
        self.pad = (
            values_to_tuple_2d(pad)
            if pad is not None
            else _pad_2d_from(self.kernel_size, self.dilation)
        )
        self.offset_scale = offset_scale
        self.dw_kernel_size = dw_kernel_size
        self.center_feature_scale = center_feature_scale
        self.remove_center = remove_center
        self.output_bias = output_bias
        self.without_pointwise = without_pointwise
        self.use_custom_offset = use_custom_offset
        self.use_jit_compile = use_jit_compile

        kh, kw = self.kernel_size
        self.num_points = kh * kw - (1 if remove_center else 0)
        self.offset_mask_dim = ((self.group * self.num_points * 3 + 7) // 8) * 8
        if self.stride != (1, 1) or self.pad != _pad_2d_from(
            self.kernel_size, self.dilation
        ):
            raise ValueError(
                "DCNv4 predicts offsets on the input grid, so only stride=1 with "
                f"pad=(dilation*(kernel-1))//2 is supported, got stride={self.stride}, "
                f"pad={self.pad}, kernel_size={self.kernel_size}, dilation={self.dilation}"
            )

    def build(self, input_shape):
        if self.use_custom_offset:
            input_shape, offset_input_shape = input_shape
            offset_channels = offset_input_shape[-1]
        else:
            offset_channels = input_shape[-1]
        channels = input_shape[-1]
        if channels is None or channels % self.group != 0:
            raise ValueError(
                f"channels must be known and divisible by group, got {channels} and {self.group}"
            )
        self.channels = channels
        self.group_channels = channels // self.group

        if self.dw_kernel_size is not None:
            self.offset_mask_dw_kernel = self.add_weight(
                name="offset_mask_dw_kernel",
                shape=(self.dw_kernel_size, self.dw_kernel_size, offset_channels, 1),
                initializer="glorot_uniform",
                trainable=True,
                dtype="float32",
            )
            self.offset_mask_dw_bias = self.add_weight(
                name="offset_mask_dw_bias",
                shape=(offset_channels,),
                initializer="zeros",
                trainable=True,
                dtype="float32",
            )
        self.offset_mask_kernel = self.add_weight(
            name="offset_mask_kernel",
            shape=(offset_channels, self.offset_mask_dim),
            initializer="zeros",
            trainable=True,
            dtype="float32",
        )
        self.offset_mask_bias = self.add_weight(
            name="offset_mask_bias",
            shape=(self.offset_mask_dim,),
            initializer="zeros",
            trainable=True,
            dtype="float32",
        )
        if not self.without_pointwise:
            self.value_proj_kernel = self.add_weight(
                name="value_proj_kernel",
                shape=(channels, channels),
                initializer="glorot_uniform",
                trainable=True,
                dtype="float32",
            )
            self.value_proj_bias = self.add_weight(
                name="value_proj_bias",
                shape=(channels,),
                initializer="zeros",
                trainable=True,
                dtype="float32",
            )
            self.output_proj_kernel = self.add_weight(
                name="output_proj_kernel",
                shape=(channels, channels),
                initializer="glorot_uniform",
                trainable=True,
                dtype="float32",
            )
            if self.output_bias:
                self.output_proj_bias = self.add_weight(
                    name="output_proj_bias",
                    shape=(channels,),
                    initializer="zeros",
                    trainable=True,
                    dtype="float32",
                )
        if self.center_feature_scale:
            self.center_feature_scale_kernel = self.add_weight(
                name="center_feature_scale_kernel",
                shape=(channels, self.group),
                initializer="zeros",
                trainable=True,
                dtype="float32",
            )
            self.center_feature_scale_bias = self.add_weight(
                name="center_feature_scale_bias",
                shape=(self.group,),
                initializer="zeros",
                trainable=True,
                dtype="float32",
            )
        super().build(input_shape)

    @staticmethod
    def _linear(x, kernel, bias=None):
        output_shape = tuple(x.shape[:-1]) + (kernel.shape[-1],)
        x = keras.ops.reshape(x, [-1, x.shape[-1]])
        x = keras.ops.matmul(x, keras.ops.cast(kernel, x.dtype))
        if bias is not None:
            x = x + keras.ops.cast(bias, x.dtype)
        return keras.ops.reshape(x, output_shape)

    def _aggregate_core(self, value, offset_mask):
        return dcnv4_core(
            value,
            offset_mask,
            kernel_size=self.kernel_size,
            stride=self.stride,
            pad=self.pad,
            dilation=self.dilation,
            group=self.group,
            offset_scale=self.offset_scale,
            remove_center=self.remove_center,
        )

    def _forward(self, x, offset):
        bs, height, width, channels = x.shape
        hout = _output_hw(
            height, self.kernel_size[0], self.stride[0], self.pad[0], self.dilation[0]
        )
        wout = _output_hw(
            width, self.kernel_size[1], self.stride[1], self.pad[1], self.dilation[1]
        )
        value = (
            x
            if self.without_pointwise
            else self._linear(x, self.value_proj_kernel, self.value_proj_bias)
        )
        if self.dw_kernel_size is not None:
            offset_mask_input = keras.ops.depthwise_conv(
                offset,
                keras.ops.cast(self.offset_mask_dw_kernel, offset.dtype),
                strides=1,
                padding="same",
            )
            offset_mask_input = offset_mask_input + keras.ops.cast(
                self.offset_mask_dw_bias, offset.dtype
            )
        else:
            offset_mask_input = offset
        offset_mask = self._linear(
            offset_mask_input, self.offset_mask_kernel, self.offset_mask_bias
        )
        output = self._aggregate_core(value, offset_mask)

        if self.center_feature_scale:
            scale = self._linear(
                output,
                self.center_feature_scale_kernel,
                self.center_feature_scale_bias,
            )
            scale = keras.ops.sigmoid(scale)
            scale = keras.ops.repeat(scale[..., None], self.group_channels, axis=-1)
            scale = keras.ops.reshape(scale, [bs, hout, wout, channels])
            output = output * (1.0 - scale) + value * scale
        if not self.without_pointwise:
            output = self._linear(
                output,
                self.output_proj_kernel,
                self.output_proj_bias if self.output_bias else None,
            )
        return output

    def call(self, inputs, training=None):
        del training
        if self.use_custom_offset:
            x, offset = tuple(inputs)
        else:
            x = offset = inputs
        return self._forward(x, offset)

    def compute_output_shape(self, input_shape):
        if self.use_custom_offset:
            return tuple(input_shape[0])
        return tuple(input_shape)

    def get_config(self):
        config = {
            "kernel_size": self.kernel_size,
            "group": self.group,
            "stride": self.stride,
            "pad": self.pad,
            "dilation": self.dilation,
            "offset_scale": self.offset_scale,
            "dw_kernel_size": self.dw_kernel_size,
            "center_feature_scale": self.center_feature_scale,
            "remove_center": self.remove_center,
            "output_bias": self.output_bias,
            "without_pointwise": self.without_pointwise,
            "use_custom_offset": self.use_custom_offset,
            "use_jit_compile": self.use_jit_compile,
        }
        return {**super().get_config(), **config}

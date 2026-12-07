# ===================================================================
# MIT License
# Copyright (c) 2024 edwardyehuang (https://github.com/edwardyehuang)
# ===================================================================

# InternImage uses direct pixel-space sampling and dilation-aware SAME padding.
# The public iseg.layers.dcn_v3 implementation preserves the legacy TF
# normalized-coordinate semantics and is not numerically interchangeable.

import keras

from iseg.utils.slash_utils import replace_slash as _N

LAYER_NORM_EPSILON = 1e-6


def _gather_spatial(inputs, indices):
    indices = keras.ops.expand_dims(indices, axis=-1)
    return keras.ops.take_along_axis(inputs, indices, axis=1)


def dcnv3_op(x, offset, mask, kernel_size, strides, padding, dilation_rate, groups, group_channels, offset_scale):
    if not isinstance(padding, str):
        raise TypeError("padding must be a string in 'SAME' or 'VALID'")

    padding = padding.upper()
    if padding not in ("SAME", "VALID"):
        raise ValueError("padding must be 'SAME' or 'VALID'")

    kernel_h, kernel_w = kernel_size
    stride_h, stride_w = strides
    dilation_h, dilation_w = dilation_rate
    batch_size, height, width, channels = x.shape
    height_out, width_out = offset.shape[1:3]

    if channels != groups * group_channels:
        raise ValueError("Input channels must equal groups * group_channels")

    effective_h = dilation_h * (kernel_h - 1) + 1
    effective_w = dilation_w * (kernel_w - 1) + 1
    pad_h = effective_h // 2 if padding == "SAME" else 0
    pad_w = effective_w // 2 if padding == "SAME" else 0
    x = keras.ops.pad(x, [[0, 0], [pad_h, pad_h], [pad_w, pad_w], [0, 0]])
    padded_height = height + 2 * pad_h
    padded_width = width + 2 * pad_w

    offset = keras.ops.reshape(offset, [batch_size, height_out, width_out, groups, kernel_h * kernel_w, 2])
    offset = keras.ops.cast(offset, x.dtype) * offset_scale

    y = keras.ops.arange(height_out, dtype=x.dtype) * stride_h + dilation_h * (kernel_h - 1) // 2
    x_coord = keras.ops.arange(width_out, dtype=x.dtype) * stride_w + dilation_w * (kernel_w - 1) // 2
    kernel_y = keras.ops.arange(kernel_h, dtype=x.dtype) * dilation_h - dilation_h * (kernel_h - 1) // 2
    kernel_x = keras.ops.arange(kernel_w, dtype=x.dtype) * dilation_w - dilation_w * (kernel_w - 1) // 2

    base_y = keras.ops.reshape(y, [1, height_out, 1, 1, 1])
    base_x = keras.ops.reshape(x_coord, [1, 1, width_out, 1, 1])
    kernel_y = keras.ops.reshape(kernel_y, [kernel_h, 1])
    kernel_x = keras.ops.reshape(kernel_x, [1, kernel_w])
    kernel_grid = keras.ops.stack(
        [
            keras.ops.broadcast_to(kernel_x, [kernel_h, kernel_w]),
            keras.ops.broadcast_to(kernel_y, [kernel_h, kernel_w]),
        ],
        axis=-1,
    )
    kernel_grid = keras.ops.reshape(kernel_grid, [1, 1, 1, 1, kernel_h * kernel_w, 2])
    base_grid = keras.ops.stack(
        [
            keras.ops.broadcast_to(base_x, [1, height_out, width_out, 1, 1]),
            keras.ops.broadcast_to(base_y, [1, height_out, width_out, 1, 1]),
        ],
        axis=-1,
    )
    sampling_locations = base_grid + kernel_grid * offset_scale + offset
    sampling_x = sampling_locations[..., 0]
    sampling_y = sampling_locations[..., 1]

    x0 = keras.ops.floor(sampling_x)
    y0 = keras.ops.floor(sampling_y)
    x1 = x0 + 1
    y1 = y0 + 1

    x0_clip = keras.ops.clip(x0, 0, padded_width - 1)
    x1_clip = keras.ops.clip(x1, 0, padded_width - 1)
    y0_clip = keras.ops.clip(y0, 0, padded_height - 1)
    y1_clip = keras.ops.clip(y1, 0, padded_height - 1)

    weights = [
        (x1_clip - sampling_x) * (y1_clip - sampling_y),
        (x1_clip - sampling_x) * (sampling_y - y0_clip),
        (sampling_x - x0_clip) * (y1_clip - sampling_y),
        (sampling_x - x0_clip) * (sampling_y - y0_clip),
    ]
    corner_x = [x0_clip, x0_clip, x1_clip, x1_clip]
    corner_y = [y0_clip, y1_clip, y0_clip, y1_clip]

    grouped_x = keras.ops.reshape(x, [batch_size, padded_height, padded_width, groups, group_channels])
    grouped_x = keras.ops.transpose(grouped_x, [0, 3, 1, 2, 4])
    grouped_x = keras.ops.reshape(
        grouped_x, [batch_size * groups, padded_height * padded_width, group_channels]
    )

    sampled = 0.0
    for weight, corner_x_value, corner_y_value in zip(weights, corner_x, corner_y):
        indices = corner_y_value * padded_width + corner_x_value
        indices = keras.ops.cast(indices, "int32")
        indices = keras.ops.transpose(indices, [0, 3, 1, 2, 4])
        indices = keras.ops.reshape(indices, [batch_size * groups, height_out * width_out * kernel_h * kernel_w])
        values = _gather_spatial(grouped_x, indices)
        values = keras.ops.reshape(
            values,
            [batch_size, groups, height_out, width_out, kernel_h * kernel_w, group_channels],
        )
        values = keras.ops.transpose(values, [0, 2, 3, 1, 4, 5])
        sampled = sampled + values * keras.ops.expand_dims(weight, axis=-1)

    mask = keras.ops.reshape(mask, [batch_size, height_out, width_out, groups, kernel_h * kernel_w, 1])
    output = keras.ops.sum(sampled * mask, axis=4)
    return keras.ops.reshape(output, [batch_size, height_out, width_out, channels])


class DeformableConvolutionV3(keras.Model):

    def __init__(
        self,
        filters=64,
        kernel_size=3,
        depthwise_kernel_size=None,
        strides=1,
        padding="SAME",
        dilation_rate=1,
        groups=4,
        offset_scale=1.0,
        activation=keras.activations.gelu,
        center_feature_scale=False,
        name=None,
    ):
        super().__init__(name=_N(name))

        assert filters % groups == 0, "filters must be divisible by groups"

        self.offset_scale = offset_scale
        self.filters = filters
        self.kernel_size = kernel_size
        self.depthwise_kernel_size = depthwise_kernel_size or kernel_size
        self.strides = strides
        self.padding = padding
        self.dilation_rate = dilation_rate
        self.activation = activation if activation is not None else keras.activations.linear
        self.groups = groups
        self.filters_per_group = filters // groups
        self.center_feature_scale = center_feature_scale

    def build(self, input_shape):
        input_channel = input_shape[-1]
        if input_channel != self.filters:
            raise ValueError("DeformableConvolutionV3 requires input channels to equal filters")

        self.dw_conv = keras.layers.DepthwiseConv2D(
            kernel_size=self.depthwise_kernel_size,
            strides=1,
            padding=self.padding.lower(),
            name=_N(f"{self.name}/dw_conv"),
        )
        self.dw_norm = keras.layers.LayerNormalization(
            epsilon=LAYER_NORM_EPSILON, name=_N(f"{self.name}/dw_conv_norm")
        )
        self.offset = keras.layers.Dense(
            units=2 * self.groups * self.kernel_size * self.kernel_size,
            kernel_initializer="zeros",
            bias_initializer="zeros",
            name=_N(f"{self.name}/offset"),
        )
        self.mask = keras.layers.Dense(
            units=self.groups * self.kernel_size * self.kernel_size,
            kernel_initializer="zeros",
            bias_initializer="zeros",
            name=_N(f"{self.name}/mask"),
        )
        self.input_proj = keras.layers.Dense(input_channel, name=_N(f"{self.name}/input_proj"))
        self.output_proj = keras.layers.Dense(self.filters, name=_N(f"{self.name}/output_proj"))

        if self.center_feature_scale:
            self.center_feature_scale_proj = keras.layers.Dense(
                self.groups, name=_N(f"{self.name}/center_feature_scale_proj")
            )

        super().build(input_shape)

    def call(self, inputs, training=False):
        batch_size, height, width, channels = inputs.shape
        x_proj = self.input_proj(inputs)

        x1 = self.dw_conv(inputs)
        x1 = self.dw_norm(x1)
        x1 = self.activation(x1)
        offset = self.offset(x1)

        mask = self.mask(x1)
        mask = keras.ops.reshape(mask, [batch_size, height, width, self.groups, -1])
        mask = keras.ops.softmax(mask, axis=-1)
        mask = keras.ops.reshape(mask, [batch_size, height, width, -1])

        x = dcnv3_op(
            x=x_proj,
            offset=offset,
            mask=mask,
            kernel_size=[self.kernel_size, self.kernel_size],
            strides=[self.strides, self.strides],
            padding=self.padding,
            dilation_rate=[self.dilation_rate, self.dilation_rate],
            groups=self.groups,
            group_channels=self.filters_per_group,
            offset_scale=self.offset_scale,
        )

        if self.center_feature_scale:
            center_feature_scale = self.center_feature_scale_proj(x1)
            center_feature_scale = keras.ops.expand_dims(center_feature_scale, axis=-1)
            center_feature_scale = keras.ops.broadcast_to(
                center_feature_scale,
                [batch_size, height, width, self.groups, self.filters_per_group],
            )
            center_feature_scale = keras.ops.reshape(center_feature_scale, [batch_size, height, width, channels])
            x = x * (1 - center_feature_scale) + x_proj * center_feature_scale

        return self.output_proj(x)

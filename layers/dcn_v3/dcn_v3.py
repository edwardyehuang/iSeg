# ===================================================================
# MIT License
# Copyright (c) 2024 edwardyehuang (https://github.com/edwardyehuang)
# ===================================================================

import keras

from iseg.layers.dcn_v3.op import dcnv3_op
from iseg.utils.keras3_utils import _N


LAYER_NORM_EPSILON = 1e-6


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
        activation="gelu",
        center_feature_scale=False,
        name=None,
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        if filters % groups != 0:
            raise ValueError("filters must be divisible by groups")
        self.offset_scale = offset_scale
        self.filters = filters
        self.kernel_size = kernel_size
        self.depthwise_kernel_size = depthwise_kernel_size or kernel_size
        self.strides = strides
        self.padding = padding
        self.dilation_rate = dilation_rate
        self.activation = keras.activations.get(activation)
        self.groups = groups
        self.filters_per_group = filters // groups
        self.center_feature_scale = center_feature_scale

    def build(self, input_shape):
        input_channel = input_shape[-1]
        if input_channel is None:
            raise ValueError("DCNv3 requires a known input channel dimension")
        if input_channel != self.filters:
            raise ValueError(
                f"DCNv3 requires filters to equal input channels, got {self.filters} "
                f"and {input_channel}"
            )

        self.dw_conv = keras.layers.DepthwiseConv2D(
            kernel_size=self.depthwise_kernel_size,
            strides=1,
            padding=self.padding.lower(),
            name=_N(f"{self.name}/dw_conv"),
        )
        self.dw_norm = keras.layers.LayerNormalization(
            epsilon=LAYER_NORM_EPSILON,
            name=_N(f"{self.name}/dw_conv_norm"),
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
        self.input_proj = keras.layers.Dense(
            input_channel, name=_N(f"{self.name}/input_proj")
        )
        self.output_proj = keras.layers.Dense(
            self.filters, name=_N(f"{self.name}/output_proj")
        )
        if self.center_feature_scale:
            self.center_feature_scale_proj = keras.layers.Dense(
                self.groups,
                name=_N(f"{self.name}/center_feature_scale_proj"),
            )
        super().build(input_shape)

    def call(self, inputs, training=False):
        batch_size, height, width, channels = inputs.shape
        if any(dim is None for dim in (batch_size, height, width, channels)):
            raise ValueError("DCNv3 requires a static NHWC input shape")

        x_proj = self.input_proj(inputs)
        x1 = self.dw_conv(inputs)
        x1 = self.dw_norm(x1)
        x1 = self.activation(x1)
        offset = self.offset(x1)
        mask = self.mask(x1)
        mask = keras.ops.reshape(
            mask, [batch_size, height, width, self.groups, -1]
        )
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
            scale = self.center_feature_scale_proj(x1)
            scale = keras.ops.broadcast_to(
                scale[..., None],
                [
                    batch_size,
                    height,
                    width,
                    self.groups,
                    self.filters_per_group,
                ],
            )
            scale = keras.ops.reshape(
                scale, [batch_size, height, width, channels]
            )
            x = x * (1.0 - scale) + x_proj * scale
        return self.output_proj(x)

    def get_config(self):
        config = {
            "filters": self.filters,
            "kernel_size": self.kernel_size,
            "depthwise_kernel_size": self.depthwise_kernel_size,
            "strides": self.strides,
            "padding": self.padding,
            "dilation_rate": self.dilation_rate,
            "groups": self.groups,
            "offset_scale": self.offset_scale,
            "activation": keras.activations.serialize(self.activation),
            "center_feature_scale": self.center_feature_scale,
        }
        return {**super().get_config(), **config}

# coding=utf-8
# Copyright 2022 The Deeplab2 Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math

import jax
import keras

from .attention import Attention
from iseg.backbones.utils.drop_path import DropPath, drop_path
from iseg.layers.normalizations import normalization
from iseg.utils.slash_utils import replace_slash as _N


def drop_connect(inputs, training, survival_prob, seed=None):
    """Drops the entire residual branch with the given survival probability."""
    return drop_path(inputs, 1.0 - survival_prob, training, seed)


def residual_add_with_drop_path(residual, shortcut, survival_prob, training, seed=None):
    """Combines residual and shortcut."""
    if survival_prob is not None and 0 < survival_prob < 1:
        residual = drop_connect(residual, training, survival_prob, seed=seed)
    return keras.ops.cast(shortcut, residual.dtype) + residual


def _drop_path_layer(survival_prob):
    drop_prob = 1.0 - survival_prob if survival_prob is not None and 0 < survival_prob < 1 else 0.0
    return DropPath(drop_prob)


class SqueezeAndExcitation(keras.Model):
    """Implementation of Squeeze-and-excitation layer."""

    def __init__(
        self,
        se_filters,
        output_filters,
        activation=keras.activations.swish,
        kernel_initializer=None,
        bias_initializer="zeros",
        name="se",
    ):
        super().__init__(name=_N(name))
        kernel_initializer = kernel_initializer or keras.initializers.RandomNormal(stddev=0.02)

        self._se_reduce = keras.layers.Conv2D(
            se_filters,
            kernel_size=1,
            strides=1,
            padding="same",
            use_bias=True,
            kernel_initializer=kernel_initializer,
            bias_initializer=bias_initializer,
            name=_N(f"{self.name}/reduce_conv2d"),
        )
        self._se_expand = keras.layers.Conv2D(
            output_filters,
            kernel_size=1,
            strides=1,
            padding="same",
            use_bias=True,
            kernel_initializer=kernel_initializer,
            bias_initializer=bias_initializer,
            name=_N(f"{self.name}/expand_conv2d"),
        )
        self.activation_fn = activation

    def call(self, inputs):
        se_tensor = keras.ops.mean(inputs, axis=(1, 2), keepdims=True)
        se_tensor = self._se_expand(self.activation_fn(self._se_reduce(se_tensor)))
        return keras.ops.cast(keras.activations.sigmoid(se_tensor), inputs.dtype) * inputs


class MBConvBlock(keras.Model):

    def __init__(
        self,
        hidden_size,
        kernel_size=3,
        expansion_rate=4,
        se_ratio=0.25,
        block_stride=1,
        pool_size=2,
        norm_class=normalization,
        activation=keras.activations.gelu,
        survival_prob=None,
        kernel_initializer=None,
        bias_initializer="zeros",
        name="mbconv",
    ):
        super().__init__(name=_N(name))
        self._activation_fn = activation
        self._norm_class = norm_class
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.expansion_rate = expansion_rate
        self.se_ratio = se_ratio
        self.block_stride = block_stride
        self.pool_size = pool_size
        self.survival_prob = survival_prob
        self.kernel_initializer = kernel_initializer or keras.initializers.RandomNormal(stddev=0.02)
        self.bias_initializer = bias_initializer
        self._drop_path = _drop_path_layer(survival_prob)

    def build(self, input_shape):
        input_size = input_shape[-1]
        inner_size = self.hidden_size * self.expansion_rate

        self._shortcut_conv = None
        if input_size != self.hidden_size:
            self._shortcut_conv = keras.layers.Conv2D(
                filters=self.hidden_size,
                kernel_size=1,
                strides=1,
                padding="same",
                kernel_initializer=self.kernel_initializer,
                bias_initializer=self.bias_initializer,
                use_bias=True,
                name=_N(f"{self.name}/shortcut_conv"),
            )

        self._shortcut_pool = None
        if self.block_stride > 1:
            self._shortcut_pool = keras.layers.AveragePooling2D(
                pool_size=self.pool_size,
                strides=self.block_stride,
                padding="same",
                name="shortcut_pool",
            )

        self._pre_norm = self._norm_class(name=_N(f"{self.name}/pre_norm"))
        self._expand_conv = keras.layers.Conv2D(
            filters=inner_size,
            kernel_size=1,
            strides=1,
            kernel_initializer=self.kernel_initializer,
            padding="same",
            use_bias=False,
            name=_N(f"{self.name}/expand_conv"),
        )
        self._expand_norm = self._norm_class(name=_N(f"{self.name}/expand_norm"))
        self._depthwise_conv = keras.layers.DepthwiseConv2D(
            kernel_size=self.kernel_size,
            strides=self.block_stride,
            depthwise_initializer=self.kernel_initializer,
            padding="same",
            use_bias=False,
            name=_N(f"{self.name}/depthwise_conv"),
        )
        self._depthwise_norm = self._norm_class(name=_N(f"{self.name}/depthwise_norm"))

        self._se = None
        if self.se_ratio is not None:
            self._se = SqueezeAndExcitation(
                se_filters=max(1, int(self.hidden_size * self.se_ratio)),
                output_filters=inner_size,
                kernel_initializer=self.kernel_initializer,
                bias_initializer=self.bias_initializer,
                name=_N(f"{self.name}/se"),
            )

        self._shrink_conv = keras.layers.Conv2D(
            filters=self.hidden_size,
            kernel_size=1,
            strides=1,
            padding="same",
            kernel_initializer=self.kernel_initializer,
            bias_initializer=self.bias_initializer,
            use_bias=True,
            name=_N(f"{self.name}/shrink_conv"),
        )

        super().build(input_shape)

    def _shortcut_branch(self, inputs):
        shortcut = inputs
        if self._shortcut_pool is not None:
            input_dtype = shortcut.dtype
            shortcut = self._shortcut_pool(shortcut)
            shortcut = keras.ops.cast(shortcut, input_dtype)
        if self._shortcut_conv is not None:
            shortcut = self._shortcut_conv(shortcut)
        return shortcut

    def call(self, inputs, training=None):
        shortcut = self._shortcut_branch(inputs)
        output = self._pre_norm(inputs, training=training)
        output = self._expand_conv(output)
        output = self._expand_norm(output, training=training)
        output = self._activation_fn(output)
        output = self._depthwise_conv(output)
        output = self._depthwise_norm(output, training=training)
        output = self._activation_fn(output)
        if self._se is not None:
            output = self._se(output)
        output = self._shrink_conv(output)
        output = self._drop_path(output, training=training)
        return keras.ops.cast(shortcut, output.dtype) + output


class MOATBlock(keras.Model):
    """Implementation of MOAT: Alternating Mobile Convolution and Attention."""

    def __init__(
        self,
        hidden_size,
        kernel_size=3,
        expansion_rate=4,
        block_stride=2,
        pool_size=2,
        norm_class=normalization,
        activation=keras.activations.gelu,
        head_size=32,
        window_size=None,
        relative_position_embedding_type="2d_multi_head",
        position_embedding_size=7,
        ln_epsilon=1e-5,
        survival_prob=None,
        kernel_initializer=None,
        bias_initializer="zeros",
        use_checkpointing_for_attention=False,
        name="moat",
    ):
        super().__init__(name=_N(name))
        self._activation_fn = activation
        self._norm_class = norm_class
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.expansion_rate = expansion_rate
        self.block_stride = block_stride
        self.pool_size = pool_size
        self.head_size = head_size
        self.window_size = window_size
        self.relative_position_embedding_type = relative_position_embedding_type
        self.position_embedding_size = position_embedding_size
        self.ln_epsilon = ln_epsilon
        self.survival_prob = survival_prob
        self.kernel_initializer = kernel_initializer or keras.initializers.RandomNormal(stddev=0.02)
        self.bias_initializer = bias_initializer
        self.use_checkpointing_for_attention = use_checkpointing_for_attention
        self._drop_path = _drop_path_layer(survival_prob)
        self._attention_drop_path = _drop_path_layer(survival_prob)

    def build(self, input_shape) -> None:
        height, width, input_size = input_shape[-3:]
        inner_size = self.hidden_size * self.expansion_rate

        if self.window_size:
            if isinstance(self.window_size, (list, tuple)) and len(self.window_size) == 2:
                self._window_height = self.window_size[0]
                self._window_width = self.window_size[1]
            else:
                raise ValueError("The window size should be a pair [height, width], if specified.")
        else:
            self._window_height = math.ceil(float(height) / self.block_stride)
            self._window_width = math.ceil(float(width) / self.block_stride)

        self._shortcut_conv = None
        if input_size != self.hidden_size:
            self._shortcut_conv = keras.layers.Conv2D(
                filters=self.hidden_size,
                kernel_size=1,
                strides=1,
                padding="same",
                kernel_initializer=self.kernel_initializer,
                bias_initializer=self.bias_initializer,
                use_bias=True,
                name=_N(f"{self.name}/shortcut_conv"),
            )

        self._shortcut_pool = None
        if self.block_stride > 1:
            self._shortcut_pool = keras.layers.AveragePooling2D(
                pool_size=self.pool_size,
                strides=self.block_stride,
                padding="same",
                name="shortcut_pool",
            )

        self._pre_norm = self._norm_class(name=_N(f"{self.name}/pre_norm"))
        self._expand_conv = keras.layers.Conv2D(
            filters=inner_size,
            kernel_size=1,
            strides=1,
            kernel_initializer=self.kernel_initializer,
            padding="same",
            use_bias=False,
            name=_N(f"{self.name}/expand_conv"),
        )
        self._expand_norm = self._norm_class(name=_N(f"{self.name}/expand_norm"))
        self._depthwise_conv = keras.layers.DepthwiseConv2D(
            kernel_size=self.kernel_size,
            strides=self.block_stride,
            depthwise_initializer=self.kernel_initializer,
            padding="same",
            use_bias=False,
            name=_N(f"{self.name}/depthwise_conv"),
        )
        self._depthwise_norm = self._norm_class(name=_N(f"{self.name}/depthwise_norm"))
        self._shrink_conv = keras.layers.Conv2D(
            filters=self.hidden_size,
            kernel_size=1,
            strides=1,
            padding="same",
            kernel_initializer=self.kernel_initializer,
            bias_initializer=self.bias_initializer,
            use_bias=True,
            name=_N(f"{self.name}/shrink_conv"),
        )
        self._attention_norm = keras.layers.LayerNormalization(
            axis=-1, epsilon=self.ln_epsilon, name=_N(f"{self.name}/attention_norm")
        )

        scale_ratio = None
        if self.relative_position_embedding_type:
            if self.position_embedding_size is None:
                raise ValueError("The position embedding size must be specified with relative position embeddings.")
            scale_ratio = [
                self._window_height / self.position_embedding_size,
                self._window_width / self.position_embedding_size,
            ]

        self._attention = Attention(
            hidden_size=self.hidden_size,
            head_size=self.head_size,
            relative_position_embedding_type=self.relative_position_embedding_type,
            scale_ratio=scale_ratio,
            kernel_initializer=self.kernel_initializer,
            bias_initializer=self.bias_initializer,
            name=_N(f"{self.name}/attention"),
        )

        super().build(input_shape)

    def _make_windows(self, inputs):
        _, height, width, channels = inputs.shape
        inputs = keras.ops.reshape(
            inputs,
            (-1, height // self._window_height, self._window_height,
             width // self._window_width, self._window_width, channels),
        )
        inputs = keras.ops.transpose(inputs, (0, 1, 3, 2, 4, 5))
        return keras.ops.reshape(inputs, (-1, self._window_height, self._window_width, channels))

    def _remove_windows(self, inputs, height, width):
        channels = inputs.shape[-1]
        inputs = keras.ops.reshape(
            inputs,
            (-1, height // self._window_height, width // self._window_width,
             self._window_height, self._window_width, channels),
        )
        inputs = keras.ops.transpose(inputs, (0, 1, 3, 2, 4, 5))
        return keras.ops.reshape(inputs, (-1, height, width, channels))

    def _shortcut_branch(self, inputs):
        shortcut = inputs
        if self._shortcut_pool is not None:
            input_dtype = shortcut.dtype
            shortcut = self._shortcut_pool(shortcut)
            shortcut = keras.ops.cast(shortcut, input_dtype)
        if self._shortcut_conv is not None:
            shortcut = self._shortcut_conv(shortcut)
        return shortcut

    def call(self, inputs, training=None):
        mbconv_shortcut = self._shortcut_branch(inputs)
        output = self._pre_norm(inputs, training=training)
        output = self._expand_conv(output)
        output = self._expand_norm(output, training=training)
        output = self._activation_fn(output)
        output = self._depthwise_conv(output)
        output = self._depthwise_norm(output, training=training)
        output = self._activation_fn(output)
        output = self._shrink_conv(output)
        output = self._drop_path(output, training=training)
        output = keras.ops.cast(mbconv_shortcut, output.dtype) + output

        attention_shortcut = output

        def _func(value):
            value = self._attention_norm(value)
            _, height, width, channels = value.shape
            if self.window_size:
                value = self._make_windows(value)
            value = self._attention(value, training=training)
            if self.window_size:
                value = self._remove_windows(value, height, width)
            else:
                value = keras.ops.reshape(value, [-1, height, width, channels])
            return value

        attention_is_built = self._attention.built and self._attention_norm.built
        func = jax.checkpoint(_func) if self.use_checkpointing_for_attention and attention_is_built else _func
        output = func(output)
        output = self._attention_drop_path(output, training=training)
        return keras.ops.cast(attention_shortcut, output.dtype) + output

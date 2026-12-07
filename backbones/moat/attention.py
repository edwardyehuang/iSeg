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

import string
from typing import Optional

import keras
import numpy as np

from iseg.utils.slash_utils import replace_slash as _N

LOOKUP_TENSOR_CACHE = {}


def generate_lookup_tensor(
    length: int,
    max_relative_position: Optional[int] = None,
    dtype=np.float32,
) -> np.ndarray:
    """Generates one-hot lookup tensor to reindex embeddings along one dimension."""
    if max_relative_position is None:
        max_relative_position = length - 1
    lookup_key = ("lookup_matrix", length, max_relative_position, str(np.dtype(dtype)))
    relative_position_range = 2 * max_relative_position + 1
    lookup_tensor_shape = (length, length, relative_position_range)

    if lookup_key not in LOOKUP_TENSOR_CACHE:
        lookup_tensor = np.zeros(lookup_tensor_shape, dtype=dtype)
        for i in range(length):
            for x in range(length):
                v = x - i + max_relative_position
                if abs(x - i) > max_relative_position:
                    continue
                lookup_tensor[i, x, v] = 1
        LOOKUP_TENSOR_CACHE[lookup_key] = lookup_tensor
    return LOOKUP_TENSOR_CACHE[lookup_key]


def reindex_2d_einsum_lookup(
    relative_position_tensor,
    height: int,
    width: int,
    max_relative_height: Optional[int] = None,
    max_relative_width: Optional[int] = None,
    h_axis: int = 0,
):
    """Reindexes 2d relative position bias with 2 independent einsum lookups."""
    height_lookup = generate_lookup_tensor(
        height, max_relative_position=max_relative_height, dtype=relative_position_tensor.dtype
    )
    width_lookup = generate_lookup_tensor(
        width, max_relative_position=max_relative_width, dtype=relative_position_tensor.dtype
    )

    non_spatial_rank = len(relative_position_tensor.shape) - 2
    non_spatial_expr = "".join(chr(ord("n") + i) for i in range(non_spatial_rank))
    prefix = non_spatial_expr[:h_axis]
    suffix = non_spatial_expr[h_axis:]

    reindexed_tensor = keras.ops.einsum(
        "{0}hw{1},ixh->{0}ixw{1}".format(prefix, suffix), relative_position_tensor, height_lookup
    )
    reindexed_tensor = keras.ops.einsum(
        "{0}ixw{1},jyw->{0}ijxy{1}".format(prefix, suffix), reindexed_tensor, width_lookup
    )

    ret_shape = list(relative_position_tensor.shape)
    ret_shape[h_axis] = height * width
    ret_shape[h_axis + 1] = height * width
    return keras.ops.reshape(reindexed_tensor, ret_shape)


class TrailDense(keras.layers.Layer):
    """A dense layer that projects features in multiple trailing axes."""

    def __init__(
        self,
        output_trailing_dimensions,
        input_begin_axis=-1,
        use_bias=True,
        kernel_initializer=None,
        bias_initializer="zeros",
        name="dense",
    ):
        super().__init__(name=_N(name))
        self._output_trailing_dimensions = list(output_trailing_dimensions)
        self._input_begin_axis = input_begin_axis
        self._use_bias = use_bias
        self._kernel_initializer = kernel_initializer or keras.initializers.RandomNormal(stddev=0.02)
        self._bias_initializer = bias_initializer

    def build(self, input_shape):
        weight_shape = tuple(input_shape[self._input_begin_axis :]) + tuple(self._output_trailing_dimensions)
        self.weight = self.add_weight(
            name="weight", shape=weight_shape, initializer=self._kernel_initializer, trainable=True
        )
        if self._use_bias:
            self.bias = self.add_weight(
                name="bias",
                shape=self._output_trailing_dimensions,
                initializer=self._bias_initializer,
                trainable=True,
            )

        input_rank = len(input_shape)
        shared_size = self._input_begin_axis % input_rank
        i_only_size = input_rank - shared_size
        o_only_size = len(self._output_trailing_dimensions)

        if input_rank + o_only_size >= len(string.ascii_uppercase):
            raise ValueError("Cannot use einsum as input rank + output rank > 26.")
        einsum_str = string.ascii_uppercase[: input_rank + o_only_size]

        offset = 0
        shared_str = einsum_str[offset : offset + shared_size]
        offset += shared_size
        i_only_str = einsum_str[offset : offset + i_only_size]
        offset += i_only_size
        o_only_str = einsum_str[offset : offset + o_only_size]

        input_str = "{}{}".format(shared_str, i_only_str)
        output_str = "{}{}".format(shared_str, o_only_str)
        weight_str = "{}{}".format(i_only_str, o_only_str)
        self.einsum_expr = "{},{}->{}".format(input_str, weight_str, output_str)

        super().build(input_shape)

    def call(self, inputs):
        output = keras.ops.einsum(self.einsum_expr, inputs, self.weight)
        if self._use_bias:
            output = output + keras.ops.cast(self.bias, output.dtype)
        return output


class Attention(keras.Model):

    def __init__(
        self,
        hidden_size,
        head_size,
        relative_position_embedding_type=None,
        scale_ratio=None,
        kernel_initializer=None,
        bias_initializer="zeros",
        name="attention",
    ):
        super().__init__(name=_N(name))

        self.num_heads = hidden_size // head_size
        self.relative_position_embedding_type = relative_position_embedding_type
        self.scale_ratio = scale_ratio
        self.kernel_initializer = kernel_initializer or keras.initializers.RandomNormal(stddev=0.02)

        self._q_proj = TrailDense(
            output_trailing_dimensions=[self.num_heads, head_size],
            kernel_initializer=self.kernel_initializer,
            bias_initializer=bias_initializer,
            name=_N(f"{self.name}/q"),
        )
        self._k_proj = TrailDense(
            output_trailing_dimensions=[self.num_heads, head_size],
            kernel_initializer=self.kernel_initializer,
            bias_initializer=bias_initializer,
            name=_N(f"{self.name}/k"),
        )
        self._v_proj = TrailDense(
            output_trailing_dimensions=[self.num_heads, head_size],
            kernel_initializer=self.kernel_initializer,
            bias_initializer=bias_initializer,
            name=_N(f"{self.name}/v"),
        )
        self._o_proj = TrailDense(
            output_trailing_dimensions=[hidden_size],
            input_begin_axis=-2,
            kernel_initializer=self.kernel_initializer,
            bias_initializer=bias_initializer,
            name=_N(f"{self.name}/o"),
        )

        self._q_scale = head_size ** -0.5

    def build(self, input_shape):
        if self.relative_position_embedding_type == "2d_multi_head":
            if len(input_shape) != 4:
                raise ValueError("The input shape should be [batch_size, height, width, channels]")
            height, width = input_shape[-3:-1]
            if self.scale_ratio is not None:
                if isinstance(self.scale_ratio, (list, tuple)) and len(self.scale_ratio) == 2:
                    height_scale, width_scale = self.scale_ratio
                elif isinstance(self.scale_ratio, (float, int)):
                    height_scale = self.scale_ratio
                    width_scale = self.scale_ratio
                else:
                    raise ValueError("scale ratio should be a number or a pair of numbers")

                relative_position_embedding_height = 2 * round(height / height_scale) - 1
                relative_position_embedding_width = 2 * round(width / width_scale) - 1
            else:
                relative_position_embedding_height = 2 * height - 1
                relative_position_embedding_width = 2 * width - 1

            self.relative_position_embedding = self.add_weight(
                name="relative_position_embedding",
                shape=[self.num_heads, relative_position_embedding_height, relative_position_embedding_width],
                initializer=self.kernel_initializer,
                trainable=True,
            )
            self._relative_position_height = height
            self._relative_position_width = width
        elif self.relative_position_embedding_type is None:
            self.relative_position_embedding = None
        else:
            raise ValueError(
                f"Unsupported relative position embedding type: {self.relative_position_embedding_type}"
            )

        super().build(input_shape)

    def _get_reindexed_position_embedding(self):
        if self.relative_position_embedding is None:
            return None

        height = self._relative_position_height
        width = self._relative_position_width
        if self.scale_ratio is not None:
            relative_position_embedding = keras.ops.expand_dims(self.relative_position_embedding, axis=-1)
            relative_position_embedding = keras.ops.image.resize(
                relative_position_embedding, [2 * height - 1, 2 * width - 1], interpolation="bilinear"
            )
            relative_position_embedding = keras.ops.squeeze(relative_position_embedding, axis=-1)
        else:
            relative_position_embedding = self.relative_position_embedding

        relative_position_embedding = keras.ops.cast(relative_position_embedding, self.compute_dtype)
        return reindex_2d_einsum_lookup(
            relative_position_embedding, height, width, height - 1, width - 1, h_axis=1
        )

    def call(self, query, training=None):
        _, height, width, channels = query.shape
        query = keras.ops.reshape(query, [-1, height * width, channels])

        q_heads = self._q_proj(query)
        k_heads = self._k_proj(query)
        v_heads = self._v_proj(query)
        q_heads = q_heads * self._q_scale

        attention_logits = keras.ops.einsum("BSNK,BTNK->BNST", q_heads, k_heads)
        reindexed_position_embedding = self._get_reindexed_position_embedding()
        if reindexed_position_embedding is not None:
            attention_logits = attention_logits + keras.ops.cast(
                reindexed_position_embedding, attention_logits.dtype
            )

        attention_probs = keras.ops.softmax(keras.ops.cast(attention_logits, "float32"), axis=-1)
        attention_probs = keras.ops.cast(attention_probs, attention_logits.dtype)
        attention_out = keras.ops.einsum("BNST,BTNK->BSNK", attention_probs, v_heads)
        return self._o_proj(attention_out)

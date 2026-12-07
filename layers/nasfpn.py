# This code is modified from the offical TensorFlow implementation of NAS-FPN
# (https://github.com/tensorflow/models/blob/v2.15.0/official/vision/modeling/decoders/nasfpn.py)

# Copyright 2023 The TensorFlow Authors. All Rights Reserved.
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

from typing import Any, List, Mapping, Optional, Tuple

from absl import logging
import keras

from iseg.layers.stable_sync_bn import SyncBatchNormalization
from iseg.utils.common import get_tensor_shape
from iseg.utils.keras3_utils import _N


NASFPN_BLOCK_SPECS = [
    (4, "attention", (1, 3), False),
    (4, "sum", (1, 5), False),
    (3, "sum", (0, 6), True),
    (4, "sum", (6, 7), True),
    (5, "attention", (7, 8), True),
    (7, "attention", (6, 9), True),
    (6, "attention", (9, 10), True),
]


def nearest_upsampling(data, scale: int, use_keras_layer: bool = False):
    if use_keras_layer:
        return keras.layers.UpSampling2D(
            size=(scale, scale), interpolation="nearest"
        )(data)

    bs, h, w, c = get_tensor_shape(data)
    if any(dim is None for dim in (h, w, c)):
        raise ValueError("nearest_upsampling requires static HWC dimensions")
    bs = -1 if bs is None else bs
    data = keras.ops.reshape(data, [bs, h, 1, w, 1, c])
    data = keras.ops.tile(data, [1, 1, scale, 1, scale, 1])
    return keras.ops.reshape(data, [bs, h * scale, w * scale, c])


class BlockSpec:
    def __init__(
        self,
        level: int,
        combine_fn: str,
        input_offsets: Tuple[int, int],
        is_output: bool,
    ):
        self.level = level
        self.combine_fn = combine_fn
        self.input_offsets = input_offsets
        self.is_output = is_output


def build_block_specs(
    block_specs: Optional[List[Tuple[Any, ...]]] = None,
) -> List[BlockSpec]:
    if not block_specs:
        block_specs = NASFPN_BLOCK_SPECS
    logging.info("Building NAS-FPN block specs: %s", block_specs)
    return [BlockSpec(*b) for b in block_specs]


@keras.saving.register_keras_serializable(package="Vision")
class NASFPN(keras.Model):
    def __init__(
        self,
        input_specs: Mapping[str, Any],
        min_level: int = 3,
        max_level: int = 7,
        block_specs: Optional[List[BlockSpec]] = None,
        use_sum_for_combination: bool = True,
        num_filters: int = 256,
        num_repeats: int = 5,
        use_separable_conv: bool = False,
        activation: str = "relu",
        use_sync_bn: bool = False,
        norm_momentum: float = 0.99,
        norm_epsilon: float = 0.001,
        kernel_initializer: str = "VarianceScaling",
        kernel_regularizer=None,
        bias_regularizer=None,
        **kwargs,
    ):
        self._config_dict = {
            "input_specs": input_specs,
            "min_level": min_level,
            "max_level": max_level,
            "num_filters": num_filters,
            "num_repeats": num_repeats,
            "use_separable_conv": use_separable_conv,
            "activation": activation,
            "use_sync_bn": use_sync_bn,
            "norm_momentum": norm_momentum,
            "norm_epsilon": norm_epsilon,
            "kernel_initializer": kernel_initializer,
            "kernel_regularizer": kernel_regularizer,
            "bias_regularizer": bias_regularizer,
        }
        self._min_level = min_level
        self._max_level = max_level
        self._block_specs = build_block_specs() if block_specs is None else block_specs
        self._use_sum_for_combination = use_sum_for_combination
        self._num_repeats = num_repeats
        self._conv_op = (
            keras.layers.SeparableConv2D if use_separable_conv else keras.layers.Conv2D
        )
        self._norm_op = SyncBatchNormalization if use_sync_bn else keras.layers.BatchNormalization
        self._bn_axis = -1 if keras.backend.image_data_format() == "channels_last" else 1
        self._norm_kwargs = {
            "axis": self._bn_axis,
            "momentum": norm_momentum,
            "epsilon": norm_epsilon,
        }
        self._activation = keras.activations.get(activation)
        self._resample_count = 0

        inputs = self._build_input_pyramid(input_specs, min_level)
        feats = []
        for level in range(self._min_level, self._max_level + 1):
            if str(level) in inputs:
                feats.append(
                    self._resample_feature_map(
                        inputs[str(level)],
                        level,
                        level,
                        num_filters,
                        name_prefix=f"resample_l{level}",
                    )
                )
            else:
                feats.append(
                    self._resample_feature_map(
                        feats[-1],
                        level - 1,
                        level,
                        num_filters,
                        name_prefix=f"resample_p{level}",
                    )
                )

        for i in range(self._num_repeats):
            output_feats = self._build_feature_pyramid(feats, i)
            feats = [
                output_feats[level]
                for level in range(self._min_level, self._max_level + 1)
            ]

        self._output_specs = {
            str(level): get_tensor_shape(output_feats[level])
            for level in range(min_level, max_level + 1)
        }
        output_feats = {str(level): output_feats[level] for level in output_feats}
        super().__init__(inputs=inputs, outputs=output_feats, **kwargs)

    def _build_input_pyramid(self, input_specs, min_level):
        if not isinstance(input_specs, dict):
            raise TypeError("input_specs must be a dict")
        if min(input_specs.keys()) > str(min_level):
            raise ValueError("Backbone min level should be less or equal to FPN min level")
        return {
            level: keras.Input(shape=tuple(spec[1:]), name=str(level))
            for level, spec in input_specs.items()
        }

    def _resample_feature_map(
        self,
        inputs,
        input_level,
        target_level,
        target_num_filters=256,
        name_prefix="resample",
    ):
        if name_prefix == "resample":
            name_prefix = f"resample_{self._resample_count}"
            self._resample_count += 1
        x = inputs
        _, _, _, input_num_filters = get_tensor_shape(x)
        if input_num_filters != target_num_filters:
            x = self._conv_op(
                filters=target_num_filters,
                kernel_size=1,
                padding="same",
                name=_N(f"{name_prefix}/separable_conv2d"),
                **self._conv_kwargs,
            )(x)
            x = self._norm_op(
                name=_N(f"{name_prefix}/bn"), **self._norm_kwargs
            )(x)

        if input_level < target_level:
            stride = int(2 ** (target_level - input_level))
            return keras.layers.MaxPool2D(
                pool_size=stride, strides=stride, padding="same"
            )(x)
        if input_level > target_level:
            scale = int(2 ** (input_level - target_level))
            return nearest_upsampling(x, scale=scale)

        compute_dtype = keras.layers.Layer().dtype_policy.compute_dtype
        if compute_dtype is not None and x.dtype != compute_dtype:
            return keras.ops.cast(x, compute_dtype)
        return x

    @property
    def _conv_kwargs(self):
        if self._config_dict["use_separable_conv"]:
            return {
                "depthwise_initializer": keras.initializers.VarianceScaling(
                    scale=2, mode="fan_out", distribution="untruncated_normal"
                ),
                "pointwise_initializer": keras.initializers.VarianceScaling(
                    scale=2, mode="fan_out", distribution="untruncated_normal"
                ),
                "bias_initializer": "zeros",
                "depthwise_regularizer": self._config_dict["kernel_regularizer"],
                "pointwise_regularizer": self._config_dict["kernel_regularizer"],
                "bias_regularizer": self._config_dict["bias_regularizer"],
            }
        return {
            "kernel_initializer": keras.initializers.VarianceScaling(
                scale=2, mode="fan_out", distribution="untruncated_normal"
            ),
            "bias_initializer": "zeros",
            "kernel_regularizer": self._config_dict["kernel_regularizer"],
            "bias_regularizer": self._config_dict["bias_regularizer"],
        }

    def _global_attention(self, feat0, feat1):
        m = keras.ops.max(feat0, axis=[1, 2], keepdims=True)
        m = keras.activations.sigmoid(m)
        return feat0 + feat1 * m

    def _build_feature_pyramid(self, feats, repeat_idx):
        num_output_connections = [0] * len(feats)
        num_output_levels = self._max_level - self._min_level + 1
        feat_levels = list(range(self._min_level, self._max_level + 1))

        for i, block_spec in enumerate(self._block_specs):
            new_level = block_spec.level
            for input_offset in block_spec.input_offsets:
                if input_offset >= len(feats):
                    raise ValueError(
                        f"input_offset ({input_offset}) is larger than num feats({len(feats)})"
                    )
            input0, input1 = block_spec.input_offsets
            node0 = feats[input0]
            node0_level = feat_levels[input0]
            num_output_connections[input0] += 1
            node0 = self._resample_feature_map(node0, node0_level, new_level)
            node1 = feats[input1]
            node1_level = feat_levels[input1]
            num_output_connections[input1] += 1
            node1 = self._resample_feature_map(node1, node1_level, new_level)

            if self._use_sum_for_combination or block_spec.combine_fn == "sum":
                new_node = node0 + node1
            elif block_spec.combine_fn == "attention":
                if node0_level >= node1_level:
                    new_node = self._global_attention(node0, node1)
                else:
                    new_node = self._global_attention(node1, node0)
            else:
                raise ValueError(f"unknown combine_fn `{block_spec.combine_fn}`.")

            if block_spec.is_output:
                for j, (feat, feat_level, num_output) in enumerate(
                    zip(feats, feat_levels, num_output_connections)
                ):
                    if num_output == 0 and feat_level == new_level:
                        num_output_connections[j] += 1
                        feat_ = self._resample_feature_map(feat, feat_level, new_level)
                        new_node += feat_

            new_node_prefix = _N(
                f"cell_{repeat_idx}/sub_policy{i}/op_after_combine{len(feat_levels)}"
            )
            new_node = self._activation(new_node)
            new_node = self._conv_op(
                filters=self._config_dict["num_filters"],
                kernel_size=(3, 3),
                padding="same",
                name=_N(f"{new_node_prefix}/conv"),
                **self._conv_kwargs,
            )(new_node)
            new_node = self._norm_op(
                name=_N(f"{new_node_prefix}/bn"), **self._norm_kwargs
            )(new_node)
            feats.append(new_node)
            feat_levels.append(new_level)
            num_output_connections.append(0)

        output_feats = {}
        for i in range(len(feats) - num_output_levels, len(feats)):
            output_feats[feat_levels[i]] = feats[i]
        logging.info("Output feature pyramid: %s", output_feats)
        return output_feats

    def get_config(self) -> Mapping[str, Any]:
        return self._config_dict

    @classmethod
    def from_config(cls, config, custom_objects=None):
        return cls(**config)

    @property
    def output_specs(self):
        return self._output_specs

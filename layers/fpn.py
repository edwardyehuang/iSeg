# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras

from iseg.layers.model_builder import ConvNormAct
from iseg.utils.common import resize_image
from iseg.utils.keras3_utils import _N
from iseg.utils.op_utils import replace_nan_or_inf


class FeaturePyramidNetwork(keras.Model):
    def __init__(self, skip_conv_filters=256, trainable=True, name=None):
        super().__init__(name=_N(name), trainable=trainable)
        self.skip_conv_filters = skip_conv_filters

    def build(self, input_shape):
        self.skip_convs = [
            ConvNormAct(self.skip_conv_filters, name=f"skip_conv_filters{i}")
            for i in range(len(input_shape) - 1)
        ]
        super().build(input_shape)

    def call(self, inputs, training=None):
        feature_map_list = list(inputs)
        x = feature_map_list[-1]
        result_endpoints = [x]
        for i in range(len(self.skip_convs) - 1, -1, -1):
            skip_feature = replace_nan_or_inf(feature_map_list[i], 0.0)
            skip_feature = self.skip_convs[i](skip_feature, training=training)
            x = resize_image(x, size=skip_feature.shape[1:3], name=f"upsample_{i}")
            x = x + skip_feature
            result_endpoints.append(x)
        result_endpoints.reverse()
        return result_endpoints


class SemanticPyramidNetworkBlock_V1(keras.Model):
    def __init__(self, filters=128, name=None):
        super().__init__(name=_N(name))
        self.filters = filters

    def build(self, input_shape):
        self.cells = [
            SemanticPyramidNetworkCell_v1(self.filters, name=f"cell_{i}")
            for i in range(len(input_shape))
        ]
        self.merge_conv = ConvNormAct(
            len(input_shape) * self.filters, (3, 3), name="merge_conv"
        )
        super().build(input_shape)

    def call(self, inputs, training=None):
        feature_map_list = list(inputs)
        y = [
            cell(feature_map, training=training)
            for cell, feature_map in zip(self.cells, feature_map_list)
        ]
        y = [y[0]] + [
            resize_image(feature, size=y[0].shape[1:3]) for feature in y[1:]
        ]
        y = keras.ops.concatenate(y, axis=-1)
        return self.merge_conv(y, training=training)


class SemanticPyramidNetworkCell_v1(keras.Model):
    def __init__(self, filters=128, name=None):
        super().__init__(name=_N(name))
        self.filters = filters

    def build(self, input_shape):
        self.conv0 = ConvNormAct(self.filters, (3, 3), name="linear_conv0")
        self.conv1 = ConvNormAct(self.filters, (3, 3), name="linear_conv1")
        super().build(input_shape)

    def call(self, inputs, training=None):
        return self.conv1(self.conv0(inputs, training=training), training=training)


class SemanticPyramidNetworkBlock_V2(keras.Model):
    def __init__(self, filters=128, trainable=True, name=None):
        super().__init__(name=_N(name), trainable=trainable)
        self.filters = filters

    def build(self, input_shape):
        self.convs = []
        self.num_feature_map = len(input_shape)
        for i in range(self.num_feature_map):
            for j in range(1 if i == 0 else i):
                self.convs.append(
                    ConvNormAct(self.filters, (3, 3), name=f"s_{i}_conv_{j}")
                )
        self.end_conv = ConvNormAct(self.filters, name="end_conv")
        super().build(input_shape)

    def call(self, inputs, training=None):
        feature_map_list = list(inputs)
        assert len(feature_map_list) == self.num_feature_map
        feature_map_sizes = [feature.shape[1:3] for feature in feature_map_list]
        results = []
        remained_convs = self.convs

        for i in range(self.num_feature_map):
            num_convs = 1 if i == 0 else i
            convs = remained_convs[:num_convs]
            remained_convs = remained_convs[num_convs:]
            x = feature_map_list[i]
            for j, conv in enumerate(convs):
                x = conv(x, training=training)
                if i > 0:
                    x = resize_image(
                        x,
                        feature_map_sizes[i - j - 1],
                        name=f"feature_{i}_resize_stage_{j}",
                    )
            results.append(x)

        y = results[0]
        for result in results[1:]:
            y = y + result
        return self.end_conv(y, training=training)

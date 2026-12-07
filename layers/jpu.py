# ================================================================
# MIT License
# Copyright (c) 2022 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras

from iseg.layers.normalizations import normalization
from iseg.layers.model_builder import ConvNormAct
from iseg.utils.common import resize_image
from iseg.utils.keras3_utils import _N


class JointPyramidUpsampling(keras.Model):
    def __init__(self, width=512, trainable=True, name=None):
        super().__init__(trainable=trainable, name=_N(name))
        self.width = width

    def build(self, input_shape):
        if len(input_shape) < 3:
            raise ValueError("JointPyramidUpsampling requires at least three endpoints")
        base_filters = self.width
        self.endpoints_convs = [
            ConvNormAct(base_filters, (3, 3), trainable=self.trainable, name=f"endpoint_conv_{i}")
            for i in range(3)
        ]
        dilation_rates = [1, 2, 4, 8]
        self.end_depthwise_convs = [
            keras.layers.DepthwiseConv2D(
                (3, 3),
                padding="same",
                dilation_rate=rate,
                trainable=self.trainable,
                name=f"end_depthwise_conv_{rate}",
            )
            for rate in dilation_rates
        ]
        self.end_depthwise_bns = [
            normalization(trainable=self.trainable, name=f"end_depthwise_bn_{rate}")
            for rate in dilation_rates
        ]
        self.end_pointwise_convs = [
            ConvNormAct(base_filters, trainable=self.trainable, name=f"end_pointwise_convs_{rate}")
            for rate in dilation_rates
        ]
        super().build(input_shape)

    def call(self, inputs, training=None):
        endpoints = list(inputs)
        num_endpoints = len(self.endpoints_convs)
        if num_endpoints > len(endpoints):
            raise ValueError("Not enough endpoints")

        endpoints = endpoints[-num_endpoints:]
        target_size = endpoints[0].shape[1:3]
        for i, endpoint in enumerate(endpoints):
            endpoint = self.endpoints_convs[i](endpoint, training=training)
            endpoints[i] = resize_image(endpoint, size=target_size)

        merged_features = keras.ops.concatenate(endpoints, axis=-1)
        results = []
        for depthwise, bn, pointwise in zip(
            self.end_depthwise_convs,
            self.end_depthwise_bns,
            self.end_pointwise_convs,
        ):
            x = depthwise(merged_features)
            x = bn(x, training=training)
            results.append(pointwise(x, training=training))
        return keras.ops.concatenate(results, axis=-1)

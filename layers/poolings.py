# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras

from iseg.layers.common_layers import extract_spatial_patches


def adaptive_average_pooling_2d(inputs, size, name=None):
    del name
    x, _, _ = extract_spatial_patches(inputs, size=size, inverse_slice=True)
    return keras.ops.mean(x, axis=(2, 4))

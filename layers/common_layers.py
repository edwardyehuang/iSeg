# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras

from iseg.utils.sugars import to_2d_tuple
from iseg.utils.keras3_utils import _N


def extract_spatial_patches(
    x,
    size=4,
    use_mean_padding_value=False,
    padding_direction=0,
    inverse_slice=False,
):
    if len(x.shape) != 4:
        raise ValueError(f"extract_spatial_patches expects NHWC input, got {x.shape}")

    batch_size, height, width, channels = x.shape
    if any(dim is None for dim in (height, width, channels)):
        raise ValueError(
            "extract_spatial_patches requires static spatial and channel dimensions"
        )
    if batch_size is None:
        batch_size = keras.ops.shape(x)[0]

    if isinstance(size, tuple):
        size = list(size)
    if not isinstance(size, list):
        size = [size, size]

    patch_size_h, patch_size_w = size
    if patch_size_h <= 0 or patch_size_w <= 0:
        raise ValueError(f"Patch sizes must be positive, got {size}")
    if padding_direction not in range(4):
        raise ValueError(f"padding_direction must be in [0, 3], got {padding_direction}")
    if use_mean_padding_value:
        raise NotImplementedError()

    r_h = height % patch_size_h
    r_w = width % patch_size_w
    pad_h = 0 if r_h == 0 else patch_size_h - r_h
    pad_w = 0 if r_w == 0 else patch_size_w - r_w
    num_row = (height + pad_h) // patch_size_h
    num_col = (width + pad_w) // patch_size_w

    possible_paddings = [
        ((0, 0), (0, pad_h), (0, pad_w), (0, 0)),
        ((0, 0), (pad_h, 0), (0, pad_w), (0, 0)),
        ((0, 0), (pad_h, 0), (pad_w, 0), (0, 0)),
        ((0, 0), (0, pad_h), (pad_w, 0), (0, 0)),
    ]
    x = keras.ops.pad(x, possible_paddings[padding_direction])

    if inverse_slice:
        shape = (
            batch_size,
            patch_size_h,
            num_row,
            patch_size_w,
            num_col,
            channels,
        )
    else:
        shape = (
            batch_size,
            num_row,
            patch_size_h,
            num_col,
            patch_size_w,
            channels,
        )
    return keras.ops.reshape(x, shape), pad_h, pad_w


class PatchEmbed(keras.Model):
    def __init__(
        self,
        patch_size=(4, 4),
        weights_patch_size=None,
        embed_filters=96,
        norm_layer=None,
        strides=None,
        padding="SAME",
        name=None,
    ):
        super().__init__(name=name)
        self.patch_size = to_2d_tuple(patch_size)
        self.weights_patch_size = to_2d_tuple(weights_patch_size)
        self.embed_filters = embed_filters
        self.norm_layer = norm_layer
        self.strides = None if strides is None else to_2d_tuple(strides)
        self.padding = padding

    def build(self, input_shape):
        weights_patch_size = self.weights_patch_size
        if weights_patch_size is None:
            weights_patch_size = self.patch_size
        if self.strides is None:
            self.strides = weights_patch_size

        self.proj = keras.layers.Conv2D(
            self.embed_filters,
            kernel_size=weights_patch_size,
            strides=self.strides,
            name=_N(f"{self.name}/projection"),
            padding=self.padding,
        )
        self.norm = (
            None
            if self.norm_layer is None
            else self.norm_layer(epsilon=1e-5, name=f"{self.name}/norm")
        )
        super().build(input_shape)

    def call(self, inputs):
        x = self.proj(inputs)
        if self.norm is not None:
            x = self.norm(x)
        return x

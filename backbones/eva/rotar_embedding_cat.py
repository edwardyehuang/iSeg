# ====================================================================
# MIT License
# Copyright (c) 2024 edwardyehuang (https://github.com/edwardyehuang)
# ====================================================================

import math

import keras


def pixel_freq_bands(
    num_bands,
    max_freq=224,
    linear_bands=True,
    dtype="float32",
):
    if linear_bands:
        bands = keras.ops.linspace(1.0, max_freq / 2, num_bands, dtype=dtype)
    else:
        max_band = math.log(max_freq) / math.log(2) - 1
        bands = keras.ops.linspace(0.0, max_band, num_bands, dtype=dtype)
        bands = keras.ops.power(2.0, bands)
    return bands * math.pi


def freq_bands(
    num_bands,
    temperature=10000.0,
    step=2,
    dtype="float32",
):
    rg = keras.ops.arange(0, num_bands, step, dtype=dtype)
    bands = rg / num_bands
    bands = keras.ops.power(temperature, bands)
    return 1.0 / bands


def build_fourier_pos_embed(
    feat_shape,
    bands=None,
    num_bands=64,
    max_res=224,
    temperature=10000.0,
    linear_bands=False,
    include_grid=False,
    in_pixels=True,
    ref_feat_shape=None,
    dtype="float32",
):
    if bands is None:
        if in_pixels:
            bands = pixel_freq_bands(
                num_bands=num_bands,
                max_freq=float(max_res),
                linear_bands=linear_bands,
                dtype=dtype,
            )
        else:
            bands = freq_bands(
                num_bands=num_bands,
                temperature=temperature,
                step=1,
                dtype=dtype,
            )

    if in_pixels:
        t = [keras.ops.linspace(-1.0, 1.0, num=size, dtype=dtype) for size in feat_shape]
    else:
        t = [keras.ops.arange(size, dtype=dtype) for size in feat_shape]

    if ref_feat_shape is not None:
        t = [x / f * r for x, f, r in zip(t, feat_shape, ref_feat_shape)]

    mesh = keras.ops.meshgrid(*t, indexing="ij")
    grid = keras.ops.stack(mesh, axis=-1)
    grid = keras.ops.expand_dims(grid, axis=-1)
    pos = grid * bands
    pos_sin = keras.ops.sin(pos)
    pos_cos = keras.ops.cos(pos)

    if include_grid:
        return grid, pos_sin, pos_cos
    return pos_sin, pos_cos


def rot(inputs):
    neg_x = -inputs[..., 1::2]
    pos_x = inputs[..., ::2]
    x = keras.ops.stack([neg_x, pos_x], axis=-1)
    return keras.ops.reshape(x, keras.ops.shape(inputs))


def apply_rot_embed_cat(x, emb):
    emb = keras.ops.cast(emb, x.dtype)
    sin_emb, cos_emb = keras.ops.split(emb, 2, axis=-1)
    return x * cos_emb + rot(x) * sin_emb


def build_rotary_pos_embed(
    feat_shape,
    bands=None,
    filters=64,
    max_res=224,
    temperature=10000,
    linear_bands=False,
    in_pixels=True,
    ref_feat_shape=None,
    dtype="float32",
):
    sin_emb, cos_emb = build_fourier_pos_embed(
        feat_shape=feat_shape,
        bands=bands,
        num_bands=filters // 4,
        max_res=max_res,
        temperature=temperature,
        linear_bands=linear_bands,
        in_pixels=in_pixels,
        ref_feat_shape=ref_feat_shape,
        dtype=dtype,
    )

    num_spatial_filters = 1
    for size in feat_shape:
        num_spatial_filters *= size

    sin_emb = keras.ops.reshape(sin_emb, [num_spatial_filters, -1])
    sin_emb = keras.ops.repeat(sin_emb, repeats=2, axis=-1)
    cos_emb = keras.ops.reshape(cos_emb, [num_spatial_filters, -1])
    cos_emb = keras.ops.repeat(cos_emb, repeats=2, axis=-1)
    return sin_emb, cos_emb


class RotaryEmbeddingCat(keras.layers.Layer):
    def __init__(
        self,
        filters,
        max_res=224,
        temperature=10000.0,
        in_pixels=True,
        linear_bands=False,
        feat_shape=None,
        ref_feat_shape=None,
        name=None,
    ):
        super().__init__(name=name)
        self.filters = filters
        self.max_res = max_res
        self.temperature = temperature
        self.in_pixels = in_pixels
        self.linear_bands = linear_bands
        self.feat_shape = feat_shape
        self.ref_feat_shape = ref_feat_shape
        self._allow_non_tensor_positional_args = True

    def build(self, input_shape):
        if self.feat_shape is None:
            if self.in_pixels:
                self.bands = pixel_freq_bands(
                    num_bands=self.filters // 4,
                    max_freq=float(self.max_res),
                    linear_bands=self.linear_bands,
                )
            else:
                self.bands = freq_bands(
                    num_bands=self.filters // 4,
                    temperature=self.temperature,
                    step=1,
                )
            self.pos_embed = None
        else:
            embeds = build_rotary_pos_embed(
                feat_shape=self.feat_shape,
                filters=self.filters,
                max_res=self.max_res,
                linear_bands=self.linear_bands,
                in_pixels=self.in_pixels,
                ref_feat_shape=self.ref_feat_shape,
            )
            self.bands = None
            self.pos_embed = keras.ops.concatenate(embeds, axis=-1)
        super().build(input_shape)

    def get_embed(self, shape=None):
        if self.bands is not None and shape is not None:
            embeds = build_rotary_pos_embed(
                shape,
                self.bands,
                in_pixels=self.in_pixels,
                ref_feat_shape=self.ref_feat_shape,
            )
            return keras.ops.concatenate(embeds, axis=-1)
        if self.pos_embed is not None:
            return self.pos_embed
        raise ValueError("get_embed() requires pre-computed pos_embed or valid shape w/ pre-computed bands")

    def call(self, inputs):
        return self.get_embed(inputs)

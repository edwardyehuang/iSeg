# ===================================================================
# MIT License
# Copyright (c) 2024 edwardyehuang (https://github.com/edwardyehuang)
# ===================================================================

import keras

from iseg.layers.dcnv2.dcnv2 import DCNv2_Base
from iseg.layers.dcnv4.dcnv4_tpu import _soft_clip


def dcnv2_core_gather(value, offset, kernel_size=(3, 3), dilation=(1, 1)):
    del dilation
    kh, kw = kernel_size
    ph, pw = (kh - 1) // 2, (kw - 1) // 2
    num_points = kh * kw
    bs, ih, iw, channels = value.shape
    if any(dim is None for dim in (bs, ih, iw, channels)):
        raise ValueError("dcnv2_core_gather requires static input shapes")

    compute_dtype = "float64" if offset.dtype == "float64" else "float32"
    patch_y = [point // kw - ph for point in range(num_points)]
    patch_x = [point % kw - pw for point in range(num_points)]
    oyox = keras.ops.cast(offset[..., : 2 * num_points], compute_dtype)
    oyox = keras.ops.reshape(oyox, [bs, ih, iw, num_points, 2])
    mask = keras.ops.sigmoid(
        keras.ops.cast(offset[..., 2 * num_points :], compute_dtype)
    )
    grid_y = (
        keras.ops.arange(ih, dtype=compute_dtype)[:, None]
        + keras.ops.convert_to_tensor(patch_y, dtype=compute_dtype)[None, :]
        + ph
    )
    grid_x = (
        keras.ops.arange(iw, dtype=compute_dtype)[:, None]
        + keras.ops.convert_to_tensor(patch_x, dtype=compute_dtype)[None, :]
        + pw
    )
    pos_y = grid_y[None, :, None, :] + oyox[..., 0]
    pos_x = grid_x[None, None, :, :] + oyox[..., 1]

    ih_pad = ih + 2 * ph
    iw_pad = iw + 2 * pw
    y_max = float(ih_pad - 1)
    x_max = float(iw_pad - 1)
    iy0 = keras.ops.floor(pos_y)
    ix0 = keras.ops.floor(pos_x)
    iy1 = keras.ops.clip(iy0 + 1.0, 0.0, y_max)
    ix1 = keras.ops.clip(ix0 + 1.0, 0.0, x_max)
    iy0 = keras.ops.clip(iy0, 0.0, y_max)
    ix0 = keras.ops.clip(ix0, 0.0, x_max)
    pos_y = keras.ops.clip(pos_y, 0.0, y_max)
    pos_x = keras.ops.clip(pos_x, 0.0, x_max)
    dy0 = pos_y - iy0
    dy1 = iy1 - pos_y
    dx0 = pos_x - ix0
    dx1 = ix1 - pos_x
    weights = [
        mask * (dy0 * dx0),
        mask * (dy0 * dx1),
        mask * (dy1 * dx0),
        mask * (dy1 * dx1),
    ]
    corner_iy = [iy1, iy1, iy0, iy0]
    corner_ix = [ix1, ix0, ix1, ix0]

    value = keras.ops.pad(
        value, ((0, 0), (ph, ph), (pw, pw), (0, 0))
    )
    value_flat = keras.ops.reshape(value, [bs * ih_pad * iw_pad, channels])
    batch_index = keras.ops.arange(bs, dtype="int32")[
        :, None, None, None
    ] * (ih_pad * iw_pad)
    output = keras.ops.zeros(
        [bs, ih, iw, num_points, channels], dtype=value.dtype
    )
    for corner in range(4):
        indices = (
            keras.ops.cast(corner_iy[corner], "int32") * iw_pad
            + keras.ops.cast(corner_ix[corner], "int32")
            + batch_index
        )
        gathered = keras.ops.take(value_flat, indices, axis=0)
        weight = keras.ops.cast(weights[corner], gathered.dtype)
        output = output + gathered * weight[..., None]
    return output


def dcnv2_core_tpu(
    value,
    offset,
    kernel_size=(3, 3),
    dilation=(1, 1),
    offset_scale=1.0,
    window_radius=2,
):
    """Apply the DCNv2 window tier's soft clipping before exact sampling."""
    num_points = kernel_size[0] * kernel_size[1]
    if window_radius != "exact":
        compute_dtype = "float64" if offset.dtype == "float64" else "float32"
        offsets = keras.ops.cast(offset[..., : 2 * num_points], compute_dtype)
        offsets = _soft_clip(offsets * offset_scale, float(window_radius))
        offset = keras.ops.concatenate(
            [offsets, offset[..., 2 * num_points :]], axis=-1
        )
    return dcnv2_core_gather(
        value, offset, kernel_size=kernel_size, dilation=dilation
    )


class DCNv2_TPU(DCNv2_Base):
    """DCNv2 with optional soft-clipped offsets for the TPU window tier."""

    def __init__(self, *args, window_radius=2, **kwargs):
        super().__init__(*args, **kwargs)
        self.window_radius = window_radius

    def _forward(self, x, offset):
        if self.window_radius == "exact":
            return super()._forward(x, offset)

        offset = keras.ops.conv(
            offset,
            keras.ops.cast(self.offset_kernel, offset.dtype),
            strides=1,
            padding="same",
            dilation_rate=self.dilation,
        )
        offset = offset + keras.ops.cast(self.offset_bias, offset.dtype)
        map_all = dcnv2_core_tpu(
            x,
            offset,
            kernel_size=self.kernel_size,
            dilation=self.dilation,
            window_radius=self.window_radius,
        )
        bs, ih, iw, channels = x.shape
        map_all = keras.ops.reshape(
            map_all, [bs * ih * iw, self.ks * channels]
        )
        final_kernel = keras.ops.reshape(
            keras.ops.cast(self.kernel, map_all.dtype),
            [self.ks * channels, self.filters],
        )
        output = keras.ops.matmul(map_all, final_kernel)
        output = keras.ops.reshape(output, [bs, ih, iw, self.filters])
        if self.use_bias:
            output = output + keras.ops.cast(self.bias, output.dtype)
        return self.activation(output)

    def get_config(self):
        return {**super().get_config(), "window_radius": self.window_radius}

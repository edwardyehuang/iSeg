# ===================================================================
# MIT License
# Copyright (c) 2024 edwardyehuang (https://github.com/edwardyehuang)
# ===================================================================

import keras

from iseg.layers.dcnv4.dcnv4_base import DCNv4_Base, dcnv4_core


def _soft_clip(x, radius):
    over = keras.ops.abs(x) - radius
    return keras.ops.where(
        over <= 0.0,
        x,
        keras.ops.sign(x) * (radius + keras.ops.tanh(over)),
    )


def dcnv4_core_tpu(
    value,
    offset_mask,
    kernel_size=(3, 3),
    stride=(1, 1),
    pad=(1, 1),
    dilation=(1, 1),
    group=4,
    offset_scale=1.0,
    remove_center=False,
    window_radius=2,
):
    """Apply the DCNv4 window tier's offset clipping before exact sampling.

    This JAX implementation shares the differentiable gather core rather than
    materializing the former TPU-specific dense window. Its values and gradients
    follow the same soft-clipped sampling semantics.
    """
    if window_radius == "exact":
        return dcnv4_core(
            value,
            offset_mask,
            kernel_size=kernel_size,
            stride=stride,
            pad=pad,
            dilation=dilation,
            group=group,
            offset_scale=offset_scale,
            remove_center=remove_center,
        )
    if offset_scale == 0:
        return dcnv4_core(
            value,
            offset_mask,
            kernel_size=kernel_size,
            stride=stride,
            pad=pad,
            dilation=dilation,
            group=group,
            offset_scale=offset_scale,
            remove_center=remove_center,
        )

    kh, kw = kernel_size
    center_h, center_w = kh // 2, kw // 2
    num_points = kh * kw - (1 if remove_center else 0)
    bs, hout, wout = offset_mask.shape[:3]
    compute_dtype = "float64" if value.dtype == "float64" else "float32"
    clipped_mask = keras.ops.cast(
        offset_mask[..., : group * num_points * 3], compute_dtype
    )
    clipped_mask = keras.ops.reshape(
        clipped_mask, [bs, hout, wout, group, 3 * num_points]
    )
    offsets = keras.ops.reshape(
        clipped_mask[..., : 2 * num_points],
        [bs, hout, wout, group, num_points, 2],
    )
    off_x = _soft_clip(offsets[..., 0] * offset_scale, float(window_radius))
    off_y = _soft_clip(offsets[..., 1] * offset_scale, float(window_radius))
    offsets = keras.ops.stack(
        [off_x / offset_scale, off_y / offset_scale], axis=-1
    )
    offsets = keras.ops.reshape(
        offsets, [bs, hout, wout, group, 2 * num_points]
    )
    clipped_mask = keras.ops.concatenate(
        [offsets, clipped_mask[..., 2 * num_points :]], axis=-1
    )
    clipped_mask = keras.ops.reshape(
        clipped_mask, [bs, hout, wout, group * num_points * 3]
    )
    return dcnv4_core(
        value,
        clipped_mask,
        kernel_size=kernel_size,
        stride=stride,
        pad=pad,
        dilation=dilation,
        group=group,
        offset_scale=offset_scale,
        remove_center=remove_center,
    )


class DCNv4_TPU(DCNv4_Base):
    """DCNv4 with the soft-clipped window-radius sampling semantics."""

    def __init__(self, *args, window_radius=2, **kwargs):
        super().__init__(*args, **kwargs)
        self.window_radius = window_radius

    def _aggregate_core(self, value, offset_mask):
        return dcnv4_core_tpu(
            value,
            offset_mask,
            kernel_size=self.kernel_size,
            stride=self.stride,
            pad=self.pad,
            dilation=self.dilation,
            group=self.group,
            offset_scale=self.offset_scale,
            remove_center=self.remove_center,
            window_radius=self.window_radius,
        )

    def get_config(self):
        return {**super().get_config(), "window_radius": self.window_radius}

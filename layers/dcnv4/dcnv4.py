# ===================================================================
# MIT License
# Copyright (c) 2024 edwardyehuang (https://github.com/edwardyehuang)
# ===================================================================

import jax

from iseg.layers.dcnv4.dcnv4_base import DCNv4_Base, dcnv4_core
from iseg.layers.dcnv4.dcnv4_tpu import dcnv4_core_tpu


class DCNv4(DCNv4_Base):
    """Use exact sampling everywhere except the soft-clipped TPU window tier."""

    def __init__(self, *args, window_radius=2, **kwargs):
        super().__init__(*args, **kwargs)
        self.window_radius = window_radius

    def _aggregate_core(self, value, offset_mask):
        if self.window_radius != "exact" and jax.default_backend() == "tpu":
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
        return super()._aggregate_core(value, offset_mask)

    def get_config(self):
        return {**super().get_config(), "window_radius": self.window_radius}

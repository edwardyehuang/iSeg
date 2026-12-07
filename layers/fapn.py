import keras

from iseg.layers.se import SqueezeAndExcitationModule
from iseg.layers.dcnv2 import DCNv2
from iseg.utils.common import resize_image
from iseg.utils.keras3_utils import _N


class FeatureSelectionModule(SqueezeAndExcitationModule):
    def __init__(self, filters=128, activation="relu", name=None):
        super().__init__(ratio=1, activation=activation, use_bias=False, name=name)
        self.filters = filters

    def build(self, input_shape):
        self.conv = keras.layers.Conv2D(
            self.filters, (1, 1), use_bias=False, name="conv"
        )
        super().build(input_shape)

    def call(self, inputs, training=None):
        x = super().call(inputs, training=training)
        x = x + keras.ops.cast(inputs, x.dtype)
        return self.conv(x)


class FeatureAlignment(keras.Model):
    def __init__(
        self,
        filters=128,
        use_dcnv4=False,
        dcnv4_group=4,
        dcnv4_dw_kernel_size=None,
        name=None,
    ):
        super().__init__(name=_N(name))
        self.filters = filters
        self.use_dcnv4 = use_dcnv4
        self.dcnv4_group = dcnv4_group
        self.dcnv4_dw_kernel_size = dcnv4_dw_kernel_size

    def build(self, input_shape):
        self.lateral_conv = FeatureSelectionModule(
            filters=self.filters, name="lateral_conv"
        )
        self.offset_conv = keras.layers.Conv2D(
            self.filters, (1, 1), use_bias=False, name="offset_conv"
        )
        if self.use_dcnv4:
            from iseg.layers.dcnv4 import DCNv4

            self.depack_l2 = DCNv4(
                kernel_size=3,
                group=self.dcnv4_group,
                dw_kernel_size=self.dcnv4_dw_kernel_size,
                use_custom_offset=True,
                use_jit_compile=True,
                name="depack_l2",
            )
        else:
            self.depack_l2 = DCNv2(
                self.filters,
                (3, 3),
                use_custom_offset=True,
                use_jit_compile=True,
                name="depack_l2",
            )
        super().build(input_shape)

    def call(self, inputs, training=None):
        feats_large, feats_small = inputs
        feats_up = resize_image(feats_small, feats_large.shape[1:3])
        feats_arm = self.lateral_conv(feats_large, training=training)
        feats_up = keras.ops.cast(feats_up, feats_arm.dtype)
        offset = keras.ops.concatenate([feats_arm, feats_up * 2], axis=-1)
        offset = self.offset_conv(offset)
        feat_align = self.depack_l2([feats_up, offset], training=training)
        feat_align = keras.activations.relu(feat_align)
        return feat_align + feats_arm


class FeatureAlignedPyramidNet(keras.Model):
    def __init__(
        self,
        skip_conv_filters=256,
        trainable=True,
        warp_coarse_feature=False,
        use_dcnv4=False,
        dcnv4_group=4,
        dcnv4_dw_kernel_size=None,
        name=None,
    ):
        super().__init__(name=_N(name), trainable=trainable)
        self.skip_conv_filters = skip_conv_filters
        self.warp_coarse_feature = warp_coarse_feature
        self.use_dcnv4 = use_dcnv4
        self.dcnv4_group = dcnv4_group
        self.dcnv4_dw_kernel_size = dcnv4_dw_kernel_size

    def build(self, input_shape):
        self.align_modules = [
            FeatureAlignment(
                self.skip_conv_filters,
                use_dcnv4=self.use_dcnv4,
                dcnv4_group=self.dcnv4_group,
                dcnv4_dw_kernel_size=self.dcnv4_dw_kernel_size,
                name=f"skip_conv_filters{i}",
            )
            for i in range(len(input_shape) - 1)
        ]
        if self.warp_coarse_feature:
            self.warp_coarse_feature = keras.layers.Dense(
                self.skip_conv_filters, name="coarse_warp_conv"
            )
        super().build(input_shape)

    def call(self, inputs, training=None):
        feature_map_list = list(inputs)
        x = feature_map_list[-1]
        if self.warp_coarse_feature:
            x = self.warp_coarse_feature(x)
        result_endpoints = [x]
        for i in range(len(self.align_modules) - 1, -1, -1):
            x = self.align_modules[i]([feature_map_list[i], x], training=training)
            result_endpoints.append(x)
        result_endpoints.reverse()
        return result_endpoints

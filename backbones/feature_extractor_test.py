import subprocess
import sys
import tempfile
import unittest

import numpy as np
import keras

import iseg.static_strings as ss
from iseg.backbones.feature_extractor import BACKBONE_NAMES, get_backbone


class FeatureExtractorTest(unittest.TestCase):
    def test_all_legacy_names_remain_registered(self):
        expected = {
            ss.RESNET9,
            ss.RESNET10,
            ss.RESNET18,
            ss.RESNET50,
            ss.RESNET52,
            ss.RESNET101,
            ss.RESNET103,
            ss.XCEPTION65,
            ss.EFFICIENTNETB0,
            ss.EFFICIENTNETB1,
            ss.EFFICIENTNETB2,
            ss.EFFICIENTNETB3,
            ss.EFFICIENTNETB4,
            ss.EFFICIENTNETB5,
            ss.EFFICIENTNETB6,
            ss.EFFICIENTNETB7,
            ss.EFFICIENTNETL2,
            ss.SWIN_TINY_224,
            ss.SWIN_BASE_384,
            ss.SWIN_LARGE_384,
            ss.MOBILENETV2,
            ss.HRNET_W48,
            ss.HRNET_W32,
            ss.CONVNEXT_TINY,
            ss.CONVNEXT_LARGE,
            ss.CONVNEXT_XLARGE,
            ss.CONVNEXT_XXLARGE,
            ss.MOAT0,
            ss.MOAT1,
            ss.MOAT2,
            ss.MOAT3,
            ss.MOAT4,
            ss.CONVNEXT_V2_NANO,
            ss.CONVNEXT_V2_TINY,
            ss.CONVNEXT_V2_LARGE,
            ss.CONVNEXT_V2_HUGE,
            ss.VIT_B,
            ss.VIT_L,
            ss.VIT_B_SAM,
            ss.INTERN_IMAGE_TINY,
            ss.INTERN_IMAGE_SMALL,
            ss.INTERN_IMAGE_HUGE,
            ss.EVA02_LARGE,
            ss.EVA02_LARGE_P14,
            ss.EVA02_TINY,
            ss.EVA02_LARGE_COCO,
            ss.EVA02_LARGE_MV,
            ss.PLACEHOLDER,
        }
        self.assertEqual(BACKBONE_NAMES, expected)

    def test_import_is_lazy(self):
        code = """
import sys
from iseg.backbones.feature_extractor import _resolve_builder
assert "iseg.backbones.resnet_common" not in sys.modules
assert "iseg.backbones.convnext" not in sys.modules
assert "iseg.backbones.eva.eva" not in sys.modules
assert _resolve_builder("convnext_tiny").__module__ == "iseg.backbones.convnext"
assert "iseg.backbones.resnet_common" not in sys.modules
assert "iseg.backbones.eva.eva" not in sys.modules
assert _resolve_builder("resnet50").__module__ == "iseg.backbones.resnet_common"
assert "iseg.backbones.eva.eva" not in sys.modules
assert _resolve_builder("eva02_large").__module__ == "iseg.backbones.eva.eva"
"""
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_get_backbone_keras3_weight_loading(self):
        from iseg.backbones.convnext import ConvNeXt

        def builder(return_endpoints=False):
            return ConvNeXt(
                depths=[1, 1, 1, 1],
                filters_list=[8, 16, 24, 32],
                drop_path_rate=0.0,
                return_endpoints=return_endpoints,
            )

        kwargs = dict(
            name=ss.CONVNEXT_TINY,
            custom_backbone_fn=builder,
            output_stride=16,
            return_endpoints=True,
            image_shape=(1, 64, 64, 3),
        )
        model = get_backbone(**kwargs)
        expected = [np.asarray(variable.value) for variable in model.weights]
        endpoints = model(keras.ops.ones((1, 64, 64, 3)), training=False)
        self.assertEqual(tuple(endpoints[-1].shape), (1, 4, 4, 32))

        with tempfile.NamedTemporaryFile(suffix=".weights.h5") as file:
            model.save_weights(file.name)
            for variable in model.weights:
                variable.assign(keras.ops.zeros_like(variable.value))
            loaded = get_backbone(weights_path=file.name, **kwargs)

        for variable, value in zip(loaded.weights, expected):
            np.testing.assert_array_equal(np.asarray(variable.value), value)

    def test_eva_keras3_position_embedding_resampling(self):
        from iseg.backbones.eva.eva import Eva

        def builder(return_endpoints=False):
            return Eva(
                pretrain_img_size=32,
                pretrain_patch_size=8,
                patch_size=8,
                embed_filters=32,
                depth=1,
                num_heads=4,
                mlp_ratio=2.0,
                swiglu_mlp=True,
                dynamic_img_size=True,
                return_endpoints=return_endpoints,
                name="eva_position_loading_test",
            )

        kwargs = dict(
            name=ss.EVA02_LARGE,
            custom_backbone_fn=builder,
            return_endpoints=True,
            image_shape=(1, 32, 32, 3),
        )
        source = get_backbone(**kwargs)
        source_position = (
            np.arange(17 * 32, dtype=np.float32).reshape(1, 17, 32) / 1000.0
        )
        source.position_embedding.assign(source_position)
        expected = {
            variable.path: np.asarray(variable.value) for variable in source.weights
        }

        with tempfile.TemporaryDirectory() as directory:
            weights_path = f"{directory}/native.weights.h5"
            source.save_weights(weights_path)
            loaded = get_backbone(
                weights_path=weights_path,
                **dict(kwargs, image_shape=(1, 64, 64, 3)),
            )

        self.assertEqual(tuple(loaded.position_embedding.shape), (1, 65, 32))
        np.testing.assert_array_equal(
            np.asarray(loaded.position_embedding.value)[:, :1], source_position[:, :1]
        )
        for variable in loaded.weights:
            if variable is not loaded.position_embedding:
                np.testing.assert_array_equal(
                    np.asarray(variable.value), expected[variable.path]
                )
        endpoints = loaded(keras.ops.ones((1, 64, 64, 3)), training=False)
        self.assertEqual(tuple(endpoints[-1].shape), (1, 8, 8, 32))


if __name__ == "__main__":
    unittest.main()

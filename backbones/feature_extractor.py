# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

from importlib import import_module

import keras

import iseg.static_strings as ss
from iseg.backbones.backbone_registry import backbone_registry_dict


_BACKBONE_BUILDERS = {
    ss.RESNET9: ("iseg.backbones.resnet_common", "resnet9"),
    ss.RESNET10: ("iseg.backbones.resnet_common", "resnet10"),
    ss.RESNET18: ("iseg.backbones.resnet_common", "resnet18"),
    ss.RESNET50: ("iseg.backbones.resnet_common", "resnet50"),
    ss.RESNET52: ("iseg.backbones.resnet_common", "resnet50"),
    ss.RESNET101: ("iseg.backbones.resnet_common", "resnet101"),
    ss.RESNET103: ("iseg.backbones.resnet_common", "resnet101"),
    ss.XCEPTION65: ("iseg.backbones.xception_common", "xception65"),
    ss.EFFICIENTNETB0: ("iseg.backbones.efficientnet", "EfficientNetB0"),
    ss.EFFICIENTNETB1: ("iseg.backbones.efficientnet", "EfficientNetB1"),
    ss.EFFICIENTNETB2: ("iseg.backbones.efficientnet", "EfficientNetB2"),
    ss.EFFICIENTNETB3: ("iseg.backbones.efficientnet", "EfficientNetB3"),
    ss.EFFICIENTNETB4: ("iseg.backbones.efficientnet", "EfficientNetB4"),
    ss.EFFICIENTNETB5: ("iseg.backbones.efficientnet", "EfficientNetB5"),
    ss.EFFICIENTNETB6: ("iseg.backbones.efficientnet", "EfficientNetB6"),
    ss.EFFICIENTNETB7: ("iseg.backbones.efficientnet", "EfficientNetB7"),
    ss.EFFICIENTNETL2: ("iseg.backbones.efficientnet", "EfficientNetL2"),
    ss.SWIN_TINY_224: ("iseg.backbones.swin", "swin_tiny_224"),
    ss.SWIN_BASE_384: ("iseg.backbones.swin", "swin_base_384"),
    ss.SWIN_LARGE_384: ("iseg.backbones.swin", "swin_large_384"),
    ss.MOBILENETV2: ("iseg.backbones.mobilenetv2_common", "MobileNetV2"),
    ss.HRNET_W48: ("iseg.backbones.hrnet", "HRNetW48"),
    ss.HRNET_W32: ("iseg.backbones.hrnet", "HRNetW32"),
    ss.CONVNEXT_TINY: ("iseg.backbones.convnext", "convnext_tiny"),
    ss.CONVNEXT_LARGE: ("iseg.backbones.convnext", "convnext_large"),
    ss.CONVNEXT_XLARGE: ("iseg.backbones.convnext", "convnext_xlarge"),
    ss.CONVNEXT_XXLARGE: ("iseg.backbones.convnext", "convnext_xxlarge"),
    ss.MOAT0: ("iseg.backbones.moat.moat", "moat0"),
    ss.MOAT1: ("iseg.backbones.moat.moat", "moat1"),
    ss.MOAT2: ("iseg.backbones.moat.moat", "moat2"),
    ss.MOAT3: ("iseg.backbones.moat.moat", "moat3"),
    ss.MOAT4: ("iseg.backbones.moat.moat", "moat4"),
    ss.CONVNEXT_V2_NANO: ("iseg.backbones.convnext_v2", "convnext_v2_nano"),
    ss.CONVNEXT_V2_TINY: ("iseg.backbones.convnext_v2", "convnext_v2_tiny"),
    ss.CONVNEXT_V2_LARGE: ("iseg.backbones.convnext_v2", "convnext_v2_large"),
    ss.CONVNEXT_V2_HUGE: ("iseg.backbones.convnext_v2", "convnext_v2_huge"),
    ss.VIT_B: ("iseg.backbones.vit", "ViT16B"),
    ss.VIT_L: ("iseg.backbones.vit", "ViT16L"),
    ss.VIT7: ("iseg.backbones.vit7.vit7", "vit7"),
    ss.VIT_B_SAM: ("iseg.backbones.vit", "ViT16B_SAM"),
    ss.INTERN_IMAGE_TINY: ("iseg.backbones.intern_image.intern_image", "intern_image_tiny"),
    ss.INTERN_IMAGE_SMALL: ("iseg.backbones.intern_image.intern_image", "intern_image_small"),
    ss.INTERN_IMAGE_HUGE: ("iseg.backbones.intern_image.intern_image", "intern_image_huge"),
    ss.EVA02_LARGE: ("iseg.backbones.eva.eva", "EVA02_large_patch16_224"),
    ss.EVA02_LARGE_P14: ("iseg.backbones.eva.eva", "EVA02_large_patch14_224"),
    ss.EVA02_TINY: ("iseg.backbones.eva.eva", "EVA02_tiny_patch_14_336"),
    ss.EVA02_LARGE_COCO: ("iseg.backbones.eva.eva", "EVA02_large_patch16_512_COCO"),
    ss.EVA02_LARGE_MV: ("iseg.backbones.eva.eva", "EVA02_large_patch16_512_MV"),
    ss.PLACEHOLDER: ("iseg.backbones.placeholder", "PlaceHolder"),
}

BACKBONE_NAMES = frozenset(_BACKBONE_BUILDERS)


def _resolve_builder(name):
    if name in backbone_registry_dict:
        return backbone_registry_dict[name]
    if name not in _BACKBONE_BUILDERS:
        raise ValueError(f"Backbone {name} currently not supported")
    module_name, builder_name = _BACKBONE_BUILDERS[name]
    return getattr(import_module(module_name), builder_name)


def _apply_output_stride(backbone, name, output_stride, resnet_multi_grids):
    if ss.RESNET in name:
        module = import_module("iseg.backbones.resnet_common")
        module.build_atrous_resnet(backbone, output_stride=output_stride)
        module.apply_multi_grid(backbone, block_index=-1, grids=resnet_multi_grids)
    elif ss.XCEPTION in name:
        module = import_module("iseg.backbones.xception_common")
        module.build_atrous_xception(backbone, output_stride=output_stride)
    elif ss.EFFICIENTNET in name:
        module = import_module("iseg.backbones.efficientnet")
        module.build_dilated_efficientnet(backbone, output_stride=output_stride)
    elif name == ss.MOBILENETV2:
        module = import_module("iseg.backbones.mobilenetv2_common")
        module.build_atrous_mobilenetv2(backbone, output_stride=output_stride)
    elif ss.CONVNEXT in name:
        module = import_module("iseg.backbones.convnext")
        module.build_dilated_convnext(backbone, output_stride=output_stride)


def _load_weights(backbone, weights_path):
    if weights_path.endswith(".weights.h5"):
        print(f"Load backbone weights {weights_path} as Keras3 H5 format")
        from iseg.backbones.weight_loading import load_keras3_h5_weights

        load_keras3_h5_weights(backbone, weights_path)
    elif weights_path.endswith(".h5"):
        print(f"Load backbone weights {weights_path} as legacy H5 format with strict coverage")
        from iseg.backbones.weight_loading import load_legacy_h5_weights

        load_legacy_h5_weights(backbone, weights_path)
    elif weights_path.endswith(".ckpt"):
        print(f"Load backbone weights {weights_path} as ckpt format")
        backbone.load_weights(weights_path)
    elif weights_path.endswith(".keras"):
        print(f"Load backbone weights {weights_path} as keras format")
        backbone.load_weights(weights_path)
    else:
        raise ValueError(f"Weights {weights_path} not supported")


def get_backbone(
    name=ss.RESNET50,
    custom_backbone_fn=None,
    output_stride=32,
    resnet_multi_grids=[1, 2, 4],
    resnet_slim=True,
    resnet_norm_method=None,
    custom_resblock=None,
    weights_path=None,
    return_endpoints=False,
    image_shape=(1, 512, 512, 3),
    label_shape=None,
    efficientnet_use_top=True,
    moat_use_pos_encoding=False,
    drop_path_rate=-1.0,
):
    name = name.lower()
    if name not in BACKBONE_NAMES and name not in backbone_registry_dict:
        raise ValueError(f"Backbone {name} currently not supported")

    general_kwargs = {"return_endpoints": return_endpoints}

    if ss.RESNET in name:
        general_kwargs.update(
            {
                "use_bias": False,
                "replace_7x7_conv": True,
                "slim_behaviour": resnet_slim,
                "custom_block": custom_resblock,
            }
        )
        if resnet_norm_method is not None:
            general_kwargs["norm_method"] = resnet_norm_method

    if ss.EFFICIENTNET in name:
        general_kwargs.update({"use_top": efficientnet_use_top})

    if ss.MOAT in name:
        general_kwargs.update({"use_pos_emb": moat_use_pos_encoding})

    if ss.CONVNEXT in name and drop_path_rate >= 0.0:
        general_kwargs.update({"drop_path_rate": drop_path_rate})

    if custom_backbone_fn is not None:
        backbone = custom_backbone_fn(**general_kwargs)
    else:
        backbone = _resolve_builder(name)(**general_kwargs)

    _apply_output_stride(backbone, name, output_stride, resnet_multi_grids)

    print(f"Keras version: {keras.__version__}")

    if label_shape is None:
        backbone(keras.ops.ones(image_shape))
    else:
        backbone((keras.ops.ones(image_shape), keras.ops.ones(label_shape)))
    print("Built backbone with real inputs")

    if weights_path is not None:
        _load_weights(backbone, weights_path)

    return backbone


def is_slim_structure(resnet):
    from iseg.backbones.resnet_common import Stack, Stack2

    stack_type = type(resnet.stacks[0])
    if stack_type is Stack:
        return False
    if stack_type is Stack2:
        return True
    raise ValueError("Unknown stack")

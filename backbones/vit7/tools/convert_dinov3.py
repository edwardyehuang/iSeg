import argparse
import os

import keras
import numpy as np

from iseg.backbones.vit7 import vit7


def convert_value(value, transpose=False, conv=False):
    value = np.asarray(value, dtype=np.float32)
    if conv:
        return np.transpose(value, (2, 3, 1, 0))
    if transpose:
        return value.T
    return value


def assign(variable, value, name, transpose=False, conv=False):
    value = convert_value(value, transpose=transpose, conv=conv)
    if tuple(variable.shape) != tuple(value.shape):
        raise ValueError(f"Shape mismatch for {name}: {variable.shape} vs {value.shape}")
    variable.assign(value)


def build_mapping(model):
    mapping = {
        "cls_token": (model.cls_token, {}),
        "storage_tokens": (model.storage_tokens, {}),
        "mask_token": (model.mask_token, {}),
        "patch_embed.proj.weight": (model.patch_embed.proj.kernel, {"conv": True}),
        "patch_embed.proj.bias": (model.patch_embed.proj.bias, {}),
        "rope_embed.periods": (model.rope_embed.periods, {}),
        "norm.weight": (model.norm.gamma, {}),
        "norm.bias": (model.norm.beta, {}),
        "local_cls_norm.weight": (model.local_cls_norm.gamma, {}),
        "local_cls_norm.bias": (model.local_cls_norm.beta, {}),
    }
    for index, block in enumerate(model.blocks):
        mapping.update(
            {
                f"blocks.{index}.norm1.weight": (block.norm1.gamma, {}),
                f"blocks.{index}.norm1.bias": (block.norm1.beta, {}),
                f"blocks.{index}.attn.qkv.weight": (block.attn.qkv.kernel, {"transpose": True}),
                f"blocks.{index}.attn.proj.weight": (block.attn.proj.kernel, {"transpose": True}),
                f"blocks.{index}.attn.proj.bias": (block.attn.proj.bias, {}),
                f"blocks.{index}.ls1.gamma": (block.ls1.gamma, {}),
                f"blocks.{index}.norm2.weight": (block.norm2.gamma, {}),
                f"blocks.{index}.norm2.bias": (block.norm2.beta, {}),
                f"blocks.{index}.mlp.w1.weight": (block.mlp.w1.kernel, {"transpose": True}),
                f"blocks.{index}.mlp.w1.bias": (block.mlp.w1.bias, {}),
                f"blocks.{index}.mlp.w2.weight": (block.mlp.w2.kernel, {"transpose": True}),
                f"blocks.{index}.mlp.w2.bias": (block.mlp.w2.bias, {}),
                f"blocks.{index}.mlp.w3.weight": (block.mlp.w3.kernel, {"transpose": True}),
                f"blocks.{index}.mlp.w3.bias": (block.mlp.w3.bias, {}),
                f"blocks.{index}.ls2.gamma": (block.ls2.gamma, {}),
            }
        )
    return mapping


def convert(source, output):
    import torch

    state = torch.load(source, map_location="cpu", weights_only=True)
    model = vit7(return_endpoints=True)
    model(keras.ops.ones((1, 32, 32, 3)), training=False)
    mapping = build_mapping(model)
    missing = sorted(set(mapping) - set(state))
    extra = sorted(set(state) - set(mapping))
    if missing or extra:
        raise ValueError(f"Non-bijective mapping: missing={missing}, extra={extra}")
    if len(model.weights) != len(state):
        raise ValueError(f"Variable count mismatch: {len(model.weights)} vs {len(state)}")
    for name, (variable, options) in mapping.items():
        assign(variable, state[name].numpy(), name, **options)
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    model.save_weights(output)
    expected_numel = sum(int(value.numel()) for value in state.values())
    actual_numel = sum(int(np.prod(variable.shape)) for variable in model.weights)
    if actual_numel != expected_numel:
        raise ValueError(f"Parameter count mismatch: {actual_numel} vs {expected_numel}")
    print(f"Converted {len(state)} variables and {expected_numel} parameters to {output}")
    return model, state


def verify_roundtrip(mapping, state, output):
    import jax

    with jax.default_device(jax.devices("cpu")[0]):
        restored = vit7(return_endpoints=True)
        restored(keras.ops.ones((1, 32, 32, 3)), training=False)
        restored.load_weights(output)
        if len(restored.weights) != len(state):
            raise ValueError("Round-trip variable count mismatch")
        sources = {
            source_variable.path: (source_name, options)
            for source_name, (source_variable, options) in mapping.items()
        }
        for variable in restored.weights:
            if variable.path not in sources:
                raise ValueError(f"Unexpected variable after round-trip: {variable.path}")
            source_name, options = sources[variable.path]
            expected = convert_value(state[source_name].numpy(), **options)
            np.testing.assert_array_equal(np.asarray(variable.value), expected)
    print("Round-trip load passed")


def verify_reference(model, state, reference_repo, image_size=32):
    import sys
    import jax
    import torch

    jax.config.update("jax_default_matmul_precision", "highest")

    sys.path.insert(0, os.path.abspath(reference_repo))
    from dinov3.hub.backbones import dinov3_vit7b16

    reference = dinov3_vit7b16(pretrained=False)
    reference.load_state_dict(state, strict=True)
    reference.eval()
    torch.manual_seed(7)
    inputs = torch.randn(1, 3, image_size, image_size)
    with torch.no_grad():
        expected = reference.forward_features(inputs)
    actual = model.forward_features(
        np.asarray(inputs).transpose(0, 2, 3, 1), training=False
    )
    for key in ("x_norm_clstoken", "x_storage_tokens", "x_norm_patchtokens", "x_prenorm"):
        expected_value = expected[key].numpy()
        actual_value = np.asarray(actual[key])
        difference = np.abs(actual_value - expected_value)
        print(key, "max_abs_diff", float(difference.max()), "mean_abs_diff", float(difference.mean()))
        np.testing.assert_allclose(actual_value, expected_value, rtol=2e-4, atol=2e-4)
    print("Official PyTorch output parity passed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--verify-reference", action="store_true")
    parser.add_argument("--reference-repo")
    parser.add_argument("--image-size", type=int, default=32)
    args = parser.parse_args()
    if args.verify_reference and args.reference_repo is None:
        parser.error("--reference-repo is required with --verify-reference")
    if args.verify_only:
        import torch

        model = vit7(return_endpoints=True)
        model(keras.ops.ones((1, 32, 32, 3)), training=False)
        mapping = build_mapping(model)
        state = torch.load(args.source, map_location="cpu", weights_only=True)
        verify_roundtrip(mapping, state, args.output)
        if args.verify_reference:
            model.load_weights(args.output)
            verify_reference(model, state, args.reference_repo, args.image_size)
        return
    model, state = convert(args.source, args.output)
    mapping = build_mapping(model)
    verify_roundtrip(mapping, state, args.output)
    if args.verify_reference:
        verify_reference(model, state, args.reference_repo, args.image_size)


if __name__ == "__main__":
    main()

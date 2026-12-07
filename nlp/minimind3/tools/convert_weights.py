"""Convert extracted NumPy weights to a Keras 3 MiniMind-3 checkpoint."""

import argparse

import numpy as np

from iseg.nlp.minimind3.minimind3_config import MiniMind3Config
from iseg.nlp.minimind3.minimind3_model import MiniMind3Model

DEFAULT_INPUT = "/home/edwardyehuang/weights/minimind3_numpy.npz"
DEFAULT_OUTPUT = "/home/edwardyehuang/weights/minimind3.weights.h5"


def assign(variable, value, transpose=False, name=""):
    value = np.asarray(value, dtype=np.float32)
    if transpose:
        value = value.T
    if tuple(variable.shape) != tuple(value.shape):
        raise ValueError(
            f"Shape mismatch for {name}: "
            f"variable {tuple(variable.shape)} vs value {value.shape}"
        )
    variable.assign(value)


def convert(npz_path, output_path, config=None):
    with np.load(npz_path, allow_pickle=False) as archive:
        weights = dict(archive)
    print(f"Loaded {len(weights)} numpy tensors from {npz_path}")

    config = config or MiniMind3Config()
    model = MiniMind3Model(config).build_model()
    consumed = set()

    def take(key):
        consumed.add(key)
        return weights[key]

    assign(
        model.embed_tokens.embeddings,
        take("model.embed_tokens.weight"),
        name="embed_tokens",
    )
    for i, block in enumerate(model.blocks):
        prefix = f"model.layers.{i}"
        attn = block.self_attn
        assign(block.input_layernorm.scale_weight, take(f"{prefix}.input_layernorm.weight"), name=f"{prefix}.input_layernorm")
        assign(attn.q_proj.kernel, take(f"{prefix}.self_attn.q_proj.weight"), transpose=True, name=f"{prefix}.q_proj")
        assign(attn.k_proj.kernel, take(f"{prefix}.self_attn.k_proj.weight"), transpose=True, name=f"{prefix}.k_proj")
        assign(attn.v_proj.kernel, take(f"{prefix}.self_attn.v_proj.weight"), transpose=True, name=f"{prefix}.v_proj")
        assign(attn.o_proj.kernel, take(f"{prefix}.self_attn.o_proj.weight"), transpose=True, name=f"{prefix}.o_proj")
        assign(attn.q_norm.scale_weight, take(f"{prefix}.self_attn.q_norm.weight"), name=f"{prefix}.q_norm")
        assign(attn.k_norm.scale_weight, take(f"{prefix}.self_attn.k_norm.weight"), name=f"{prefix}.k_norm")
        assign(block.post_attention_layernorm.scale_weight, take(f"{prefix}.post_attention_layernorm.weight"), name=f"{prefix}.post_attention_layernorm")
        assign(block.mlp.gate_proj.kernel, take(f"{prefix}.mlp.gate_proj.weight"), transpose=True, name=f"{prefix}.gate_proj")
        assign(block.mlp.up_proj.kernel, take(f"{prefix}.mlp.up_proj.weight"), transpose=True, name=f"{prefix}.up_proj")
        assign(block.mlp.down_proj.kernel, take(f"{prefix}.mlp.down_proj.weight"), transpose=True, name=f"{prefix}.down_proj")
    assign(model.norm.scale_weight, take("model.norm.weight"), name="model.norm")

    leftover = set(weights) - consumed
    if leftover:
        raise ValueError(f"Unconverted weights left in npz: {sorted(leftover)}")

    logits, _ = model(np.asarray([[1, 2]], dtype=np.int32))
    logits = np.asarray(logits)
    print(
        f"Sanity forward: logits shape {logits.shape}, "
        f"mean {logits.mean():.4f}, std {logits.std():.4f}"
    )
    model.save_weights(output_path)
    print(f"Saved Keras weights to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    convert(args.input, args.output)


if __name__ == "__main__":
    main()

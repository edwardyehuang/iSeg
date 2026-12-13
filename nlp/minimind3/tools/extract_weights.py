"""Extracts minimind-3 torch/safetensors weights into a plain numpy .npz.

Run this in an environment with torch and safetensors:

    python iseg/nlp/minimind3/tools/extract_weights.py --safetensors /path/to/model.safetensors --output /path/to/minimind3_numpy.npz

The resulting .npz keeps the original safetensors key names and can be
loaded in a Keras 3/JAX environment by `convert_weights.py`.
"""

import argparse

import numpy as np
from safetensors.numpy import load_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--safetensors", required=True, help="Path to model.safetensors")
    parser.add_argument("--output", required=True, help="Destination NumPy .npz path")
    args = parser.parse_args()

    state_dict = load_file(args.safetensors)
    print(f"Loaded {len(state_dict)} tensors from {args.safetensors}")
    for key, value in sorted(state_dict.items()):
        print(f"  {key}: {value.shape} {value.dtype}")

    np.savez(args.output, **state_dict)
    print(f"Saved numpy weights to {args.output}")


if __name__ == "__main__":
    main()

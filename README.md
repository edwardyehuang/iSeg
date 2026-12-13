## iSeg : A Keras 3 + JAX Library for Semantic Segmentation

[![Anaconda-Server Badge](https://anaconda.org/conda-forge/tensorflow-gpu/badges/version.svg)](https://anaconda.org/conda-forge/tensorflow-gpu)

### News

Dec-13-2026: Hello, JAX! Our JAX implementation is now public.

Sept-28-2025: Add weights for DINOv3 ConvNeXt-L and ConvNeXt-T. ViT weights are coming soon.

Sept-04-2025: Add support for TPUv5e. We will support TPUv6e in next few months.

March-14-2024: Add support for Gemma (Keras 2.15 compatible).

March-05-2024: Add support for keras 3.

January-14-2024: Add support for TensorFlow 2.15

January-11-2024: Add [EVA02](https://github.com/baaivision/EVA/tree/master/EVA-02).

January-02-2024: Add DCNv3 and InternImage backbone.

April-01-2023: Add weights for ViT-SAM.

March-17-2023: Drop the support for old ResNet-50/101 h5 weights. Updated versions have been provided.

March-01-2023: Add support of TPU pod training, we will add an example project soon.

January-03-2023: Add support of [ConvNeXtV2](https://arxiv.org/abs/2301.00808).

November-12-2022: Add support of [MOAT](https://arxiv.org/abs/2210.01820).

September-7-2022: Drop support for TensorFlow < 2.10

March-16-2022: We add an example project in [here](https://github.com/edwardyehuang/CAR), which is the offical implementation of the paper [CAR: Class-aware Regularizations for Semantic Segmentation](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136880514.pdf)

March-16-2022: The backbone weights are now available in [here](backbones/README.md), we will add more in future.


<img src="demo.png" width=400>

## Features
### Backbone support (Inputs size free)

- [x] Modern ResNet
- [x] Xception-65
- [x] MobileNetV2
- [x] EfficientNetV1
- [x] Feature Pyramid Network
- [x] HRNet
- [x] Vision Transformer
- [x] Swin Transformer 
- [x] MobileNetV2
- [x] ConvNeXt
- [x] MOAT
- [x] ConvNeXtV2
- [x] InternImage
- [x] EVA02

All backbones are independent of input size.

Weights can be downloaded in [here](backbones/README.md)

### Other features
- [x] Mixed precision training and inference
- [x] Fully deterministic result (100%, see https://github.com/NVIDIA/framework-determinism)
- [x] Training and inference on GPU <= 8
- [x] Training and inference on TPU/TPU Pod
- [x] Typical image augmentation
- [x] Support for Windows 10/11
- [x] Support for Windows WSL2
- [x] Support for Apple M1 chip macOS


## Requirements

* JAX port: Python 3.12, JAX 0.12.1, Keras 3.16.0, TensorFlow CPU 2.22.0, and Orbax 0.12.4. Use the exact installation steps below.
* Legacy branches: TensorFlow >= 2.10 (for iseg <= 0.04, TensorFlow >= 2.4).

## Installation (Conda, JAX + Keras 3)

Use a dedicated Conda environment for this JAX setup. TensorFlow is used only for `tf.data`, TFRecord, and CPU input adapters; model computation, distribution, and checkpoints use JAX/Keras 3.

For Linux with NVIDIA GPUs, use a CUDA-12-compatible driver. The `cuda12` extra selects `jax-cuda12-plugin[with-cuda]` and the NVIDIA runtime wheels, so a full CUDA Toolkit installation is not required when using the pip installation path.

```bash
conda create -n jax-0-12-1 python=3.12 pip -y
conda activate jax-0-12-1
python -m pip install --upgrade pip setuptools wheel

python -m pip install \
  "jax[cuda12]==0.12.1" \
  keras==3.16.0 tensorflow-cpu==2.22.0 \
  orbax-checkpoint==0.12.4 ml-dtypes==0.7.0 optree==0.20.0 \
  tensorboard==2.22.0

python -m pip install \
  numpy==2.5.5 scipy==1.18.1 matplotlib==3.11.2 \
  pillow==13.0.0 h5py==3.14.0 tqdm==4.70.1 \
  GitPython==3.2.1 absl-py==2.5.1 rich==15.0.0 pytest==9.1.1
```

`MiniMind3Tokenizer` and the MiniMind3 chat demo additionally require `tokenizers==0.23.1`; the JAX model itself does not.

Use `tensorflow-cpu`, rather than a TensorFlow CUDA package, to avoid installing a second, incompatible CUDA/cuDNN stack. For TPU, install the official JAX TPU build instead of `jax-cuda12-plugin` and `jax-cuda12-pjrt`, while keeping the same Keras, TensorFlow CPU, and Orbax versions.

The NVIDIA driver must support the runtime packages selected by pip. If the driver is older than those packages, upgrade the driver or use a compatible self-installed CUDA/cuDNN with `jax[cuda12-local]`. Do not mix the pip runtime wheels with an older local CUDA installation. When using the pip runtime wheels, clear `LD_LIBRARY_PATH` before verification; for a self-installed CUDA, configure it to point to that installation instead.

Set the backend and, when desired, disable memory preallocation:

```bash
unset LD_LIBRARY_PATH
export KERAS_BACKEND=jax
export XLA_PYTHON_CLIENT_PREALLOCATE=false
```

Verify the installation:

```bash
python - <<'PY'
import jax
import keras
import numpy as np
import tensorflow as tf
import orbax.checkpoint as ocp

print("JAX:", jax.__version__)
print("Keras:", keras.__version__)
print("Keras backend:", keras.backend.backend())
print("TensorFlow:", tf.__version__)
print("Orbax:", ocp.__version__)
print("GPU devices:", jax.devices("gpu"))
assert keras.backend.backend() == "jax"
assert jax.devices("gpu")

batch = next(iter(tf.data.Dataset.from_tensor_slices(
    {"image": np.zeros((2, 8, 8, 3), dtype=np.float32)}
).batch(1)))
print("tf.data batch:", batch["image"].shape)
PY
```

## Automatic hybrid mesh

The JAX distribution setup uses `ModelParallel` for both data and model parallelism. For a global batch size `B` and device count `N`, the mesh `(data replicas, model shards)` is derived automatically:

- `B >= N`: requires `B % N == 0`, uses `(N, 1)`, which is data parallelism.
- `B < N`: requires `N % B == 0`, uses `(B, N / B)`, combining data and model parallelism.
- `B == 1`: uses `(1, N)`, so one sample spans all devices.

The model shard count is not a user setting. Invalid batch sizes raise an error instead of silently padding data or changing the mesh. Variable layouts are selected from actual variable names and shapes; unsupported variables remain replicated.

## Legacy TensorFlow 2.15 installation

The following order can avoid many bugs.
Make sure the NVIDIA and CUDA driver is the latest version.

```
conda create -n tf215 python=3.10 tqdm matplotlib gitpython -c conda-forge
pip install --upgrade pip setuptools
pip install --no-cache-dir --extra-index-url https://pypi.nvidia.com tensorrt-libs==8.6.1
pip install tensorflow[and-cuda]==2.15 ml-dtypes
pip install tensorflow-text==2.15
pip install keras-nlp==0.8.2
```
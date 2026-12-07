# ================================================================
# MIT License
# Copyright (c) 2022 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras


def drop_path(inputs, drop_prob, training, seed=None):
    if not training or drop_prob == 0.0:
        return inputs

    keep_prob = 1.0 - drop_prob
    shape = (inputs.shape[0],) + (1,) * (len(inputs.shape) - 1)
    random_tensor = keras.random.uniform(
        shape,
        minval=keep_prob,
        maxval=1.0 + keep_prob,
        dtype=inputs.dtype,
        seed=seed,
    )
    return inputs / keep_prob * keras.ops.floor(random_tensor)

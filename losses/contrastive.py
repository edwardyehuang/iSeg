# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras


def contrastive_loss(y_true, y_pred, margin=1.0):
    y_pred = keras.ops.convert_to_tensor(y_pred)
    y_true = keras.ops.cast(y_true, y_pred.dtype)
    margin = keras.ops.cast(margin, y_pred.dtype)

    return y_true * keras.ops.square(y_pred) + (1.0 - y_true) * keras.ops.square(
        keras.ops.maximum(margin - y_pred, 0.0)
    )

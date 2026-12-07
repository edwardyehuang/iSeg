# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras


def smooth_l1_loss(y_true, y_pred):
    y_true = keras.ops.cast(y_true, "float32")
    y_pred = keras.ops.cast(y_pred, "float32")

    diff = keras.ops.abs(y_true - y_pred)
    loss = keras.ops.where(diff < 1.0, 0.5 * keras.ops.square(diff), diff - 0.5)
    return keras.ops.mean(loss)

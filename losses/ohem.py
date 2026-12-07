# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras


def ohem_selector(loss, y_true, y_pred, batch_size=4, thresh=None, min_kept=100000):
    batch_min_kept = keras.ops.cast(min_kept * batch_size, "int32")

    if thresh is not None:
        seg_prob = keras.ops.softmax(y_pred, axis=-1)
        seg_prob = seg_prob * keras.ops.cast(y_true, seg_prob.dtype)
        seg_prob = keras.ops.max(seg_prob, axis=-1)
        non_zeros_count = keras.ops.count_nonzero(seg_prob)
        last_valid_index = keras.ops.maximum(non_zeros_count - 1, 0)
        batch_min_kept = keras.ops.minimum(batch_min_kept, last_valid_index)
        batch_min_kept = keras.ops.minimum(
            batch_min_kept, keras.ops.shape(seg_prob)[0] - 1
        )
        sorted_prob = keras.ops.flip(keras.ops.sort(seg_prob), axis=0)
        min_threshold = sorted_prob[batch_min_kept]
        threshold = keras.ops.maximum(min_threshold, thresh)
        return keras.ops.where(seg_prob < threshold, loss, 0.0)

    batch_min_kept = keras.ops.minimum(
        batch_min_kept, keras.ops.shape(loss)[0] - 1
    )
    sorted_loss = keras.ops.flip(keras.ops.sort(loss), axis=0)
    threshold = sorted_loss[batch_min_kept]
    return keras.ops.where(loss > threshold, loss, 0.0)


def get_ohem_fn(thresh=None, min_kept=100000):
    def wrapper_fn(y_true, y_pred, loss, batch_size):
        return ohem_selector(loss, y_true, y_pred, batch_size, thresh, min_kept)

    return wrapper_fn

# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras


def remove_squeezable_dimensions(labels, predictions, expected_rank_diff=0, name=None):
    del name
    labels = keras.ops.convert_to_tensor(labels)
    predictions = keras.ops.convert_to_tensor(predictions)
    rank_diff = len(predictions.shape) - len(labels.shape)
    if rank_diff == expected_rank_diff + 1 and predictions.shape[-1] == 1:
        predictions = keras.ops.squeeze(predictions, axis=-1)
    elif rank_diff == expected_rank_diff - 1 and labels.shape[-1] == 1:
        labels = keras.ops.squeeze(labels, axis=-1)
    return labels, predictions


def _resolve_num_classes(labels, predictions, num_classes):
    if num_classes is not None:
        return int(num_classes)
    maximum = keras.ops.maximum(
        keras.ops.max(predictions), keras.ops.max(labels)
    )
    return int(maximum) + 1


def confusion_matrix(
    labels,
    predictions,
    num_classes=None,
    weights=None,
    dtype="int32",
    name=None,
):
    del name
    labels, predictions = remove_squeezable_dimensions(labels, predictions)
    labels = keras.ops.cast(keras.ops.reshape(labels, (-1,)), "int32")
    predictions = keras.ops.cast(keras.ops.reshape(predictions, (-1,)), "int32")
    num_classes = _resolve_num_classes(labels, predictions, num_classes)

    if weights is None:
        weights = keras.ops.ones_like(labels, dtype=dtype)
    else:
        weights = keras.ops.cast(keras.ops.reshape(weights, (-1,)), dtype)

    label_one_hot = keras.ops.cast(
        keras.ops.one_hot(labels, num_classes), dtype
    )
    prediction_one_hot = keras.ops.cast(
        keras.ops.one_hot(predictions, num_classes), dtype
    )
    label_one_hot = label_one_hot * weights[:, None]
    return keras.ops.matmul(
        keras.ops.transpose(label_one_hot), prediction_one_hot
    )


def batch_confusion_matrix(
    labels,
    predictions,
    num_classes=None,
    weights=None,
    dtype="int32",
    name=None,
):
    del name
    labels, predictions = remove_squeezable_dimensions(labels, predictions)
    labels = keras.ops.cast(labels, "int32")
    predictions = keras.ops.cast(predictions, "int32")
    batch_size = labels.shape[0]
    labels = keras.ops.reshape(labels, (batch_size, -1))
    predictions = keras.ops.reshape(predictions, (batch_size, -1))
    num_classes = _resolve_num_classes(labels, predictions, num_classes)

    if weights is None:
        weights = keras.ops.ones_like(labels, dtype=dtype)
    else:
        weights = keras.ops.cast(
            keras.ops.reshape(weights, (batch_size, -1)), dtype
        )

    label_one_hot = keras.ops.cast(
        keras.ops.one_hot(labels, num_classes), dtype
    )
    prediction_one_hot = keras.ops.cast(
        keras.ops.one_hot(predictions, num_classes), dtype
    )
    label_one_hot = label_one_hot * weights[..., None]
    return keras.ops.matmul(
        keras.ops.transpose(label_one_hot, axes=(0, 2, 1)),
        prediction_one_hot,
    )

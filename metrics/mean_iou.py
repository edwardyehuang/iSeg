# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras

from iseg.metrics.confusion_matrix import confusion_matrix, batch_confusion_matrix


def _divide_no_nan(x, y):
    safe_y = keras.ops.where(y != 0, y, keras.ops.ones_like(y))
    return keras.ops.where(y != 0, x / safe_y, keras.ops.zeros_like(x))


def get_class_confusion_matrix(
    y_true,
    y_pred,
    num_class=21,
    sample_weight=None,
    dtype="float32",
):
    y_true = keras.ops.cast(keras.ops.reshape(y_true, (-1,)), dtype)
    y_pred = keras.ops.cast(keras.ops.reshape(y_pred, (-1,)), dtype)
    if sample_weight is not None:
        sample_weight = keras.ops.cast(
            keras.ops.reshape(sample_weight, (-1,)), dtype
        )
    return confusion_matrix(
        y_true,
        y_pred,
        num_class,
        weights=sample_weight,
        dtype=dtype,
    )


def get_batch_class_confusion_matrix(
    y_true,
    y_pred,
    num_class=21,
    sample_weight=None,
    dtype="float32",
):
    y_true = keras.ops.cast(y_true, dtype)
    y_pred = keras.ops.cast(y_pred, dtype)
    batch_size = y_true.shape[0]
    y_true = keras.ops.reshape(y_true, (batch_size, -1))
    y_pred = keras.ops.reshape(y_pred, (batch_size, -1))
    if sample_weight is not None:
        sample_weight = keras.ops.cast(
            keras.ops.reshape(sample_weight, (batch_size, -1)), dtype
        )
    return batch_confusion_matrix(
        y_true,
        y_pred,
        num_class,
        weights=sample_weight,
        dtype=dtype,
    )


def get_per_class_miou(cm, dtype="float32", row_axis=-2, col_axis=-1):
    sum_over_row = keras.ops.cast(keras.ops.sum(cm, axis=row_axis), dtype)
    sum_over_col = keras.ops.cast(keras.ops.sum(cm, axis=col_axis), dtype)
    true_positives = keras.ops.cast(
        keras.ops.diagonal(cm, axis1=row_axis, axis2=col_axis), dtype
    )
    denominator = sum_over_row + sum_over_col - true_positives
    num_valid_entries = keras.ops.sum(
        keras.ops.cast(denominator != 0, dtype), axis=-1
    )
    return _divide_no_nan(true_positives, denominator), num_valid_entries


def per_class_miou_to_mean_miou(iou, num_valid_entries):
    return _divide_no_nan(keras.ops.sum(iou), num_valid_entries)


class MeanIOU(keras.metrics.Metric):
    def __init__(self, num_classes, name=None, dtype=None):
        super().__init__(name=name, dtype=dtype or "float32")
        self.num_classes = num_classes
        self.total_cm = self.add_weight(
            name="total_confusion_matrix",
            shape=(num_classes, num_classes),
            initializer="zeros",
        )

    def update_state(self, y_true, y_pred, sample_weight=None):
        current_cm = get_class_confusion_matrix(
            y_true,
            y_pred,
            self.num_classes,
            sample_weight,
            dtype=self._dtype,
        )
        self.total_cm.assign_add(current_cm)

    def result(self):
        iou, num_valid_entries = self.per_class_result()
        return per_class_miou_to_mean_miou(iou, num_valid_entries)

    def per_class_result(self):
        return get_per_class_miou(self.total_cm.value, dtype=self._dtype)

    def reset_state(self):
        self.total_cm.assign(keras.ops.zeros_like(self.total_cm.value))

    def reset_states(self):
        self.reset_state()

    def get_config(self):
        config = super().get_config()
        config["num_classes"] = self.num_classes
        return config

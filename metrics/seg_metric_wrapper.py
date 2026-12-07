# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras


def reshape_with_cond(x, target_shape, condition=True):
    if condition:
        return keras.ops.reshape(x, target_shape)
    return x


def process_seg_metric_inputs(
    y_true,
    y_pred,
    num_class=21,
    ignore_label=255,
    use_class_prob_as_pred=True,
    flatten_outputs=True,
    set_ignore_label_to_zero=True,
):
    y_true = keras.ops.cast(y_true, "int32")
    if len(y_pred.shape) == 4:
        if len(y_true.shape) == 3:
            y_true = keras.ops.expand_dims(y_true, axis=-1)
        if y_true.shape[1:3] != y_pred.shape[1:3]:
            y_true = keras.ops.image.resize(
                y_true,
                size=(y_pred.shape[1], y_pred.shape[2]),
                interpolation="nearest",
            )
        y_true = keras.ops.cast(y_true, "int32")

    if use_class_prob_as_pred:
        y_pred = reshape_with_cond(y_pred, (-1, num_class), flatten_outputs)
        y_pred = keras.ops.argmax(y_pred, axis=-1)
    else:
        y_pred = reshape_with_cond(y_pred, (-1,), flatten_outputs)

    y_pred = keras.ops.cast(y_pred, "int32")
    y_true = reshape_with_cond(y_true, (-1,), flatten_outputs)
    not_ignore_mask = keras.ops.not_equal(y_true, ignore_label)

    if ignore_label == 0:
        y_true = y_true - 1
    if set_ignore_label_to_zero:
        y_true = keras.ops.where(
            not_ignore_mask, y_true, keras.ops.zeros_like(y_true)
        )

    return y_true, y_pred, keras.ops.cast(not_ignore_mask, "float32")


class SegMetricWrapper(keras.metrics.Metric):
    def __init__(self, metric, num_class=21, ignore_label=255, name=None):
        super().__init__(name=name)
        self.metric = metric
        self.num_class = num_class
        self.ignore_label = ignore_label
        self._pre_compute_fn_list = []

    def add_pre_compute_fn(self, fn):
        if fn is not None:
            self._pre_compute_fn_list.append(fn)

    def update_state(self, y_true, y_pred, sample_weight=None):
        del sample_weight
        for pre_compute_fn in self._pre_compute_fn_list:
            y_true, y_pred = pre_compute_fn(y_true, y_pred)
        y_true, y_pred, not_ignore_mask = process_seg_metric_inputs(
            y_true=y_true,
            y_pred=y_pred,
            num_class=self.num_class,
            ignore_label=self.ignore_label,
        )
        self.metric.update_state(y_true, y_pred, not_ignore_mask)

    def result(self):
        return self.metric.result()

    def reset_state(self):
        self.metric.reset_state()

    def reset_states(self):
        self.reset_state()

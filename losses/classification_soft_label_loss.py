# ================================================================
# MIT License
# Copyright (c) 2026 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras


class ClassificationSoftLabelCrossentropyLoss(keras.losses.Loss):
    def __init__(
        self,
        num_class=1000,
        ignore_label=255,
        batch_size=2,
        reduction=False,
        class_weights=None,
        from_logits=True,
        label_smoothing=0.0,
        from_soft_label=False,
        name=None,
        **kwargs,
    ):
        del batch_size, kwargs
        if isinstance(reduction, bool):
            reduction = None if reduction else "sum_over_batch_size"
        super().__init__(name=name, reduction=reduction)
        self.num_class = int(num_class)
        self.ignore_label = ignore_label
        self.class_weights = class_weights
        self.from_logits = from_logits
        self.label_smoothing = float(label_smoothing)
        self.from_soft_label = from_soft_label

    def _to_soft_targets(self, y_true):
        is_soft = (
            len(y_true.shape) > 1
            and y_true.shape[-1] == self.num_class
            and (self.from_soft_label or "float" in y_true.dtype.name)
        )
        if is_soft:
            return keras.ops.cast(
                keras.ops.reshape(y_true, (-1, self.num_class)), "float32"
            ), None

        sparse = keras.ops.cast(keras.ops.reshape(y_true, (-1,)), "int32")
        valid_mask = keras.ops.not_equal(sparse, self.ignore_label)
        sparse = keras.ops.where(
            valid_mask, sparse, keras.ops.zeros_like(sparse)
        )
        targets = keras.ops.one_hot(
            sparse, self.num_class, dtype="float32"
        )
        return targets, keras.ops.cast(valid_mask, "float32")

    def call(self, y_true, y_pred):
        y_pred = keras.ops.cast(
            keras.ops.reshape(y_pred, (-1, self.num_class)), "float32"
        )
        targets, valid_mask = self._to_soft_targets(y_true)

        if self.label_smoothing > 0:
            targets = targets * (1.0 - self.label_smoothing)
            targets = targets + self.label_smoothing / self.num_class

        loss = keras.losses.categorical_crossentropy(
            targets,
            y_pred,
            from_logits=self.from_logits,
        )
        if self.class_weights is not None:
            weights = keras.ops.convert_to_tensor(
                self.class_weights, dtype="float32"
            )
            weights = keras.ops.reshape(weights, (1, self.num_class))
            loss = loss * keras.ops.sum(targets * weights, axis=-1)
        if valid_mask is not None:
            loss = loss * valid_mask
        return loss

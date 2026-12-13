import keras

from iseg.utils.common import get_tensor_shape, get_tensor_rank


class SegLossBase(keras.losses.Loss):
    def __init__(
        self,
        num_class=21,
        ignore_label=255,
        batch_size=2,
        reduction=False,
        from_logits=True,
        class_weights=None,
        from_soft_label=False,
        name=None,
    ):
        if isinstance(reduction, bool):
            reduction = "sum_over_batch_size" if not reduction else None
        super().__init__(name=name, reduction=reduction)
        self.num_class = num_class
        self.ignore_label = ignore_label
        self.batch_size = batch_size
        self.from_logits = from_logits
        self.class_weights = class_weights
        self.from_soft_label = from_soft_label

    def call(self, y_true, y_pred):
        return self.internal_call(y_true, y_pred)

    def is_soft_label(self, y_true):
        return (
            self.from_soft_label
            and len(y_true.shape) > 1
            and y_true.shape[-1] == self.num_class
        )

    def internal_call(self, y_true, y_pred):
        from_soft_label = self.is_soft_label(y_true)
        if not from_soft_label and get_tensor_rank(y_true) == 2:
            y_true = keras.ops.squeeze(y_true, axis=-1)
        elif from_soft_label:
            for _ in range(4 - get_tensor_rank(y_true)):
                y_true = keras.ops.expand_dims(y_true, 1)

        y_pred_shapes = get_tensor_shape(y_pred, return_list=True)
        if len(y_pred_shapes) == 2:
            for _ in range(3 - get_tensor_rank(y_true)):
                y_true = keras.ops.expand_dims(y_true, 1)
            y_pred = keras.ops.expand_dims(keras.ops.expand_dims(y_pred, 1), 1)
        elif len(y_pred_shapes) != 4:
            raise ValueError(
                "y_pred should have shape [batch,h,w,num_class] or [batch,num_class]"
            )

        y_true, y_pred, valid_mask = self.internal_preprocess(y_true, y_pred)
        return self.compute_loss_forwards(y_true, y_pred, valid_mask=valid_mask)

    def internal_preprocess(self, y_true, y_pred):
        float_dtype = "float32"
        y_pred = keras.ops.cast(y_pred, float_dtype)

        if not self.is_soft_label(y_true):
            y_true = keras.ops.cast(y_true, "int32")
            height, width = y_pred.shape[1], y_pred.shape[2]
            y_true = keras.ops.expand_dims(y_true, axis=-1)
            if y_true.shape[1:3] != (height, width):
                y_true = keras.ops.image.resize(
                    y_true,
                    size=(height, width),
                    interpolation="nearest",
                )
            y_true = keras.ops.cast(keras.ops.squeeze(y_true, axis=-1), "int32")
            valid_mask = self.compute_valid_mask(y_true, dtype=float_dtype)
        else:
            y_true = keras.ops.cast(y_true, float_dtype)
            valid_mask = None

        y_true, y_pred = self.before_compute_loss_forward(y_true, y_pred)
        return y_true, y_pred, valid_mask

    def compute_valid_mask(self, y_true, dtype=None):
        dtype = dtype or y_true.dtype
        valid_mask = keras.ops.cast(
            keras.ops.not_equal(y_true, self.ignore_label), dtype
        )
        return keras.ops.reshape(valid_mask, (y_true.shape[0], -1))

    def before_compute_loss_forward(self, y_true, y_pred):
        return y_true, y_pred

    def compute_loss_forwards(self, y_true, y_pred, valid_mask=None):
        raise NotImplementedError("compute_loss_forwards() is not implemented")

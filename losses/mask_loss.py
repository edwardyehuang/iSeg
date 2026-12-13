import keras

from iseg.utils.common import get_tensor_shape
from iseg.utils.op_utils import replace_nan_or_inf
from iseg.losses.seg_loss_base import SegLossBase


class MaskLoss(SegLossBase):
    def __init__(
        self,
        num_class=21,
        ignore_label=255,
        batch_size=2,
        reduction=False,
        from_logits=True,
        class_weights=None,
        use_sigmoid_loss=True,
        use_dice_loss=True,
        use_ce_loss=True,
        ce_loss_coefficient=1.0,
        sigmoid_loss_coefficient=20.0,
        dice_loss_coefficient=1.0,
        apply_focal_sigmoid_loss=True,
        apply_focal_ce_loss=False,
        apply_class_balancing=False,
        from_soft_label=False,
        label_smoothing=0.0,
        name=None,
    ):
        super().__init__(
            num_class=num_class,
            ignore_label=ignore_label,
            batch_size=batch_size,
            reduction=reduction,
            from_logits=from_logits,
            class_weights=class_weights,
            from_soft_label=from_soft_label,
            name=name,
        )
        self.use_sigmoid_loss = use_sigmoid_loss
        self.use_dice_loss = use_dice_loss
        self.use_ce_loss = use_ce_loss
        self.ce_loss_coefficient = ce_loss_coefficient
        self.sigmoid_loss_coefficient = sigmoid_loss_coefficient
        self.dice_loss_coefficient = dice_loss_coefficient
        self.apply_focal_sigmoid_loss = apply_focal_sigmoid_loss
        self.apply_focal_ce_loss = apply_focal_ce_loss
        self.apply_class_balancing = apply_class_balancing
        self.label_smoothing = label_smoothing

    def compute_loss_forwards(self, y_true, y_pred, valid_mask=None):
        batch_size, height, width, num_class = get_tensor_shape(y_pred)
        if self.ignore_label == 0:
            y_true = y_true - 1

        if self.is_soft_label(y_true):
            y_true_one_hot = y_true
        else:
            y_true_one_hot = keras.ops.one_hot(y_true, self.num_class)
        y_true_one_hot = keras.ops.cast(y_true_one_hot, "float32")
        y_true_one_hot = keras.ops.transpose(y_true_one_hot, (0, 3, 1, 2))
        y_true_one_hot = keras.ops.reshape(
            y_true_one_hot, (batch_size, num_class, -1)
        )
        y_pred = keras.ops.reshape(
            keras.ops.transpose(y_pred, (0, 3, 1, 2)),
            (batch_size, num_class, -1),
        )
        loss_list = []

        if self.use_sigmoid_loss:
            if self.apply_focal_sigmoid_loss:
                sigmoid_loss = keras.losses.binary_focal_crossentropy(
                    y_true_one_hot,
                    y_pred,
                    from_logits=self.from_logits,
                    apply_class_balancing=self.apply_class_balancing,
                    label_smoothing=self.label_smoothing,
                    axis=1,
                )
            else:
                sigmoid_loss = keras.losses.binary_crossentropy(
                    y_true_one_hot,
                    y_pred,
                    from_logits=self.from_logits,
                    label_smoothing=self.label_smoothing,
                    axis=1,
                )
            sigmoid_loss = replace_nan_or_inf(sigmoid_loss, 0.0)
            loss_list.append(sigmoid_loss * self.sigmoid_loss_coefficient)

        if self.use_dice_loss:
            weighted_mask = (
                keras.ops.expand_dims(valid_mask, axis=1)
                if valid_mask is not None
                else None
            )
            dice_loss = dice(
                y_true_one_hot,
                y_pred,
                from_logits=self.from_logits,
                weighted_mask=weighted_mask,
            )
            dice_loss = keras.ops.expand_dims(dice_loss, axis=-1)
            dice_loss = dice_loss * self.dice_loss_coefficient
            dice_loss = dice_loss + keras.ops.zeros(
                (batch_size, height * width), dtype=dice_loss.dtype
            )
            loss_list.append(replace_nan_or_inf(dice_loss, 0.0))

        if self.use_ce_loss:
            y_true_ce = keras.ops.reshape(
                keras.ops.transpose(y_true_one_hot, (0, 2, 1)),
                (-1, num_class),
            )
            y_pred_ce = keras.ops.reshape(
                keras.ops.transpose(y_pred, (0, 2, 1)),
                (-1, num_class),
            )
            if self.apply_focal_ce_loss:
                ce_loss = keras.losses.categorical_focal_crossentropy(
                    y_true_ce,
                    y_pred_ce,
                    from_logits=self.from_logits,
                    label_smoothing=self.label_smoothing,
                )
            else:
                ce_loss = keras.losses.categorical_crossentropy(
                    y_true_ce,
                    y_pred_ce,
                    from_logits=self.from_logits,
                    label_smoothing=self.label_smoothing,
                )
            ce_loss = keras.ops.reshape(ce_loss, (batch_size, -1))
            ce_loss = replace_nan_or_inf(ce_loss, 0.0)
            loss_list.append(ce_loss * self.ce_loss_coefficient)

        if not loss_list:
            raise ValueError("At least one MaskLoss component must be enabled")
        loss = loss_list[0]
        for component in loss_list[1:]:
            loss = loss + component
        if valid_mask is not None:
            loss = loss * valid_mask
        return loss


def dice(y_true, y_pred, from_logits=False, weighted_mask=None):
    y_pred = keras.ops.convert_to_tensor(y_pred)
    y_true = keras.ops.cast(y_true, y_pred.dtype)
    batch_size = y_pred.shape[0]
    if from_logits:
        y_pred = keras.ops.sigmoid(y_pred)
    if weighted_mask is not None:
        weighted_mask = keras.ops.cast(weighted_mask, y_pred.dtype)
        y_pred = y_pred * weighted_mask
        y_true = y_true * weighted_mask

    inputs = keras.ops.reshape(y_true, (batch_size, -1))
    targets = keras.ops.reshape(y_pred, (batch_size, -1))
    intersection = keras.ops.sum(inputs * targets, axis=-1) * 2.0
    intersection = intersection + keras.config.epsilon()
    denominator = (
        keras.ops.sum(targets, axis=-1)
        + keras.ops.sum(inputs, axis=-1)
        + keras.config.epsilon()
    )
    safe_denominator = keras.ops.where(
        denominator != 0, denominator, keras.ops.ones_like(denominator)
    )
    return 1.0 - intersection / safe_denominator

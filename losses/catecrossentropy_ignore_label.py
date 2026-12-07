# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras


def catecrossentropy_ignore_label_loss(
    num_class=21,
    ignore_label=255,
    class_weights=None,
    batch_size=2,
    reduction=False,
    pre_compute_fn=None,
    post_compute_fn=None,
    from_logits=True,
    use_focal_loss=False,
    focal_loss_gamma=2.0,
    focal_loss_alpha=0.25,
):
    if use_focal_loss:
        print(f"Use focal loss, alpha={focal_loss_alpha}, gamma={focal_loss_gamma}")
        loss_func = keras.losses.CategoricalFocalCrossentropy(
            alpha=focal_loss_alpha,
            gamma=focal_loss_gamma,
            from_logits=from_logits,
            reduction=None,
        )
    else:
        loss_func = keras.losses.CategoricalCrossentropy(
            from_logits=from_logits,
            reduction=None,
        )

    def weighted_loss(y_true, y_pred):
        local_batch_size = keras.ops.shape(y_pred)[0]
        if pre_compute_fn is not None:
            y_true, y_pred = pre_compute_fn(y_true, y_pred)

        y_true = keras.ops.cast(y_true, "int32")
        y_pred = keras.ops.reshape(y_pred, (-1, num_class))
        y_true = keras.ops.reshape(y_true, (-1,))
        not_ignore_mask = keras.ops.not_equal(y_true, ignore_label)

        if ignore_label == 0:
            y_true = y_true - 1

        one_hot_label = keras.ops.one_hot(y_true, num_class)
        sample_weights = keras.ops.cast(not_ignore_mask, "float32")

        if class_weights is not None and len(class_weights) > 0:
            if len(class_weights) != num_class:
                raise ValueError("class_weights must have num_class entries")
            weights = keras.ops.convert_to_tensor(class_weights, dtype="float32")
            weights = keras.ops.cast(weights, one_hot_label.dtype)
            weights = keras.ops.sum(weights * one_hot_label, axis=-1)
            sample_weights = sample_weights * weights

        loss_value = loss_func(
            one_hot_label, y_pred, sample_weight=sample_weights
        )
        if post_compute_fn is not None:
            loss_value = post_compute_fn(
                one_hot_label, y_pred, loss_value, local_batch_size
            )
        if reduction:
            loss_value = keras.ops.sum(loss_value) / batch_size
        return loss_value

    return weighted_loss

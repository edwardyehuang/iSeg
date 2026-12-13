# ================================================================
# MIT License
# Copyright (c) 2026 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import numpy as np
import keras

from iseg.metrics.mean_iou import MeanIOU
from iseg.metrics.seg_metric_wrapper import SegMetricWrapper
from iseg.losses.catecrossentropy_ignore_label import catecrossentropy_ignore_label_loss
from iseg.losses.classification_soft_label_loss import ClassificationSoftLabelCrossentropyLoss
from iseg.metrics.classification_metric_wrapper import (
    classification_top1_metric,
    classification_topk_metric,
)
from iseg.core_model import SegBase
from iseg.utils.keras_ops import capture_func
from iseg.utils.train_utils import exclude_no_weight_decay_layers_in_optimizer


def reset_optimizer_state(optimizer, trainable_variables):
    base_optimizer = getattr(optimizer, "inner_optimizer", optimizer)
    base_optimizer.build(trainable_variables)
    for variable in base_optimizer.variables:
        name = variable.name.lower()
        is_learning_rate = (
            "learning_rate" in name or name.startswith("lr:") or "/lr:" in name
        )
        if not is_learning_rate:
            variable.assign(keras.ops.zeros_like(variable.value))


def _create_optimizer(optimizer, model):
    if not isinstance(optimizer, (list, tuple)):
        return optimizer
    if len(optimizer) == 0:
        raise ValueError("optimizer list must not be empty")
    if len(optimizer) == 1:
        return optimizer[0]

    optimizers = list(optimizer)
    variable_map = {}
    groups_fn = getattr(model, "multi_optimizers_layers", None)
    groups = groups_fn() if callable(groups_fn) else None
    if groups is not None:
        if len(groups) != len(optimizers):
            raise ValueError("optimizer count must match multi-optimizer layer groups")
        for sub_optimizer, group in zip(optimizers, groups):
            layers = group if isinstance(group, (list, tuple)) else [group]
            for layer in layers:
                for variable in layer.weights:
                    variable_map[id(variable)] = sub_optimizer

    def select_optimizer(variable):
        selected = variable_map.get(id(variable))
        if selected is not None:
            return selected
        multiplier = getattr(variable, "lr_multiplier", 1.0)
        for sub_optimizer in optimizers:
            ratio = getattr(sub_optimizer, "_lr_ratio", 1.0)
            if np.isclose(multiplier, ratio):
                variable.lr_multiplier = 1.0
                return sub_optimizer
        return optimizers[0]

    return keras.optimizers.MultiOptimizer(select_optimizer)


def create_compiled_model(
    model: SegBase,
    num_class,
    ignore_label=255,
    class_weights=None,
    batch_size=1,
    epoch_steps=1000,
    initial_epoch=0,
    jit_compile=None,
    optimizer=None,
    reset_optimizer=False,
    loss_config=None,
    metrics_config=None,
):
    if not isinstance(model, SegBase):
        raise TypeError("model must inherit from SegBase")

    if loss_config is not None:
        output_key = model._index_to_output_key(0)
        losses = {
            output_key: ClassificationSoftLabelCrossentropyLoss(
                num_class=num_class,
                ignore_label=ignore_label,
                from_logits=loss_config.from_logits,
                from_soft_label=loss_config.from_soft_label,
                label_smoothing=loss_config.label_smoothing,
            )
        }
        metrics = [
            classification_top1_metric(num_class=num_class, name=""),
            classification_topk_metric(num_class=num_class, name="", k=5),
        ]
        losses_weights = None
        if getattr(model, "num_aux_loss", 0) > 0:
            losses_func = getattr(model, "custom_losses", None)
            if losses_func is None or not callable(losses_func):
                raise ValueError(
                    "Classification models with auxiliary outputs must define custom_losses"
                )
            configured_losses = losses_func(
                num_class=num_class,
                ignore_label=ignore_label,
                class_weights=class_weights,
                batch_size=batch_size,
                reduction=False,
            )
            losses.update(
                {
                    key: value
                    for key, value in configured_losses.items()
                    if key != output_key
                }
            )
            losses_weights_func = capture_func(model, "custom_losses_weights")
            if losses_weights_func is not None:
                losses_weights = losses_weights_func()
            metrics_func = getattr(model, "custom_metrics", None)
            if metrics_func is not None and callable(metrics_func):
                metrics = metrics_func(num_class, ignore_label)
    else:
        losses_func = getattr(model, "custom_losses", None)
        if losses_func is None or not callable(losses_func):
            losses_func = catecrossentropy_ignore_label_loss
        losses = losses_func(
            num_class=num_class,
            ignore_label=ignore_label,
            class_weights=class_weights,
            batch_size=batch_size,
            reduction=False,
        )

        losses_weights = None
        losses_weights_func = capture_func(model, "custom_losses_weights")
        if losses_weights_func is not None:
            losses_weights = losses_weights_func()

        if metrics_config is None:
            metrics_func = getattr(model, "custom_metrics", None)
            if metrics_func is None or not callable(metrics_func):
                metrics_func = _get_default_metrics
            metrics = metrics_func(num_class, ignore_label)
        else:
            metrics = metrics_config

    if optimizer is not None:
        exclude_no_weight_decay_layers_in_optimizer(
            optimizer=optimizer,
            model=model,
        )
        optimizer = _create_optimizer(optimizer, model)

    model.compile(
        optimizer=optimizer if optimizer is not None else "sgd",
        metrics=metrics,
        loss=losses,
        loss_weights=losses_weights,
        jit_compile=jit_compile,
    )

    if reset_optimizer and optimizer is not None:
        reset_optimizer_state(model.optimizer, model.trainable_variables)
    if initial_epoch != -1 and optimizer is not None:
        model.optimizer.iterations.assign(epoch_steps * initial_epoch)
    return model


def _get_default_metrics(num_class, ignore_label):
    iou_metrics = MeanIOU(num_class)
    return [
        SegMetricWrapper(
            iou_metrics,
            num_class=num_class,
            ignore_label=ignore_label,
            name="IOU",
        )
    ]

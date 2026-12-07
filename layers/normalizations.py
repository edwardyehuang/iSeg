# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras

from iseg.layers.groupnorm import GroupNormalization


GLOBAL = "global"
BATCH_NORM = "batch_norm"
GROUP_NROM = "group_norm"


def global_norm_method():
    return BATCH_NORM


def normalization(
    axis: int = -1,
    momentum=0.9,
    epsilon: float = 1e-3,
    center: bool = True,
    scale: bool = True,
    beta_initializer="zeros",
    gamma_initializer="ones",
    moving_mean_initializer="zeros",
    moving_variance_initializer="ones",
    beta_regularizer=None,
    gamma_regularizer=None,
    beta_constraint=None,
    gamma_constraint=None,
    groups=16,
    method=GLOBAL,
    trainable=True,
    name: str = None,
    **kwargs,
):
    if method == GLOBAL or method is None:
        method = global_norm_method()
    kwargs.pop("synchronized", None)
    common_kwargs = dict(
        axis=axis,
        momentum=momentum,
        epsilon=epsilon,
        center=center,
        scale=scale,
        beta_initializer=beta_initializer,
        gamma_initializer=gamma_initializer,
        moving_mean_initializer=moving_mean_initializer,
        moving_variance_initializer=moving_variance_initializer,
        beta_regularizer=beta_regularizer,
        gamma_regularizer=gamma_regularizer,
        beta_constraint=beta_constraint,
        gamma_constraint=gamma_constraint,
        trainable=trainable,
        name=name or BATCH_NORM,
        **kwargs,
    )

    if method == BATCH_NORM:
        return keras.layers.BatchNormalization(
            synchronized=False,
            **common_kwargs,
        )
    if method == GROUP_NROM:
        return GroupNormalization(
            groups=groups,
            axis=axis,
            epsilon=epsilon,
            center=center,
            scale=scale,
            beta_initializer=beta_initializer,
            gamma_initializer=gamma_initializer,
            beta_regularizer=beta_regularizer,
            gamma_regularizer=gamma_regularizer,
            beta_constraint=beta_constraint,
            gamma_constraint=gamma_constraint,
            trainable=trainable,
            name=name or GROUP_NROM,
            **kwargs,
        )
    raise ValueError(f"Not support norm method = {method}")

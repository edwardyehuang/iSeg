# ===================================================================
# MIT License
# Copyright (c) 2023 edwardyehuang (https://github.com/edwardyehuang)
# ===================================================================

from keras.losses import CategoricalFocalCrossentropy, categorical_focal_crossentropy


def _categorical_focal_crossentropy(
    target,
    output,
    alpha=0.25,
    gamma=2.0,
    from_logits=False,
    axis=-1,
):
    return categorical_focal_crossentropy(
        target,
        output,
        alpha=alpha,
        gamma=gamma,
        from_logits=from_logits,
        axis=axis,
    )


__all__ = [
    "categorical_focal_crossentropy",
    "CategoricalFocalCrossentropy",
]

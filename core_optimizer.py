# ================================================================
# MIT License
# Copyright (c) 2021 edwardyehuang (https://github.com/edwardyehuang)
# ================================================================

import keras

import iseg.optimizers.modern as modern_optimizers
from iseg.optimizers.polydecay import WarmUpPolyDecay


def get_optimizer(
    distribute_strategy,
    initial_lr=0.007,
    end_lr=0.0,
    epoch_steps=1000,
    train_epoch=30,
    warmup_steps=0,
    warmup_lr=0.0,
    decay_strategy="poly",
    poly_decay_power=0.9,
    optimizer="sgd",
    sgd_momentum_rate=0.9,
    adamw_weight_decay=0.0001,
    clipnorm=None,
    clipvalue=None,
):
    kwargs = dict(
        distribute_strategy=distribute_strategy,
        initial_lr=initial_lr,
        end_lr=end_lr,
        epoch_steps=epoch_steps,
        train_epoch=train_epoch,
        warmup_steps=warmup_steps,
        warmup_lr=warmup_lr,
        decay_strategy=decay_strategy,
        poly_decay_power=poly_decay_power,
        optimizer=optimizer,
        sgd_momentum_rate=sgd_momentum_rate,
        adamw_weight_decay=adamw_weight_decay,
        clipnorm=clipnorm,
        clipvalue=clipvalue,
    )
    print("Optimizer info : **********************")
    print(kwargs)

    for key, value in list(kwargs.items()):
        if isinstance(value, tuple):
            value = list(value)
            kwargs[key] = value
        if isinstance(value, list):
            if not value:
                raise ValueError(f"{key} must not be empty")
            if len(value) == 1:
                kwargs[key] = value[0]

    list_sizes = {
        len(value) for value in kwargs.values() if isinstance(value, list)
    }
    if len(list_sizes) > 1:
        raise ValueError("List-valued optimizer options must have the same length")
    max_list_size = list_sizes.pop() if list_sizes else 0

    if max_list_size <= 1:
        result = _get_optimizer(**kwargs)
        result._lr_ratio = 1.0
        return result

    initial_lrs = kwargs["initial_lr"]
    first_lr = initial_lrs[0]
    optimizer_list = []
    for i in range(max_list_size):
        sub_kwargs = {
            key: value[i] if isinstance(value, list) else value
            for key, value in kwargs.items()
        }
        result = _get_optimizer(**sub_kwargs)
        result._lr_ratio = (
            initial_lrs[i] / first_lr if first_lr != 0 else float(i)
        )
        optimizer_list.append(result)
    return optimizer_list


def _get_optimizer(
    distribute_strategy,
    initial_lr=0.007,
    end_lr=0.0,
    epoch_steps=1000,
    train_epoch=30,
    warmup_steps=0,
    warmup_lr=0.003,
    decay_strategy="poly",
    poly_decay_power=0.9,
    optimizer="sgd",
    sgd_momentum_rate=0.9,
    adamw_weight_decay=0.0001,
    clipnorm=None,
    clipvalue=None,
):
    learning_rate = initial_lr
    steps = epoch_steps * train_epoch
    if decay_strategy == "poly":
        learning_rate = WarmUpPolyDecay(
            learning_rate,
            steps,
            end_learning_rate=end_lr,
            power=poly_decay_power,
            warmup_steps=warmup_steps,
            warmup_learning_rate=warmup_lr,
        )
    elif decay_strategy == "cosine":
        initial = warmup_lr if warmup_steps > 0 else learning_rate
        warmup_target = learning_rate if warmup_steps > 0 else None
        learning_rate = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=initial,
            decay_steps=steps,
            alpha=float(end_lr) / float(learning_rate),
            warmup_steps=warmup_steps,
            warmup_target=warmup_target,
        )
    elif decay_strategy != "none":
        raise ValueError(f"Unsupported decay strategy: {decay_strategy}")

    with distribute_strategy.scope():
        if optimizer == "sgd":
            return modern_optimizers.SGD(
                learning_rate=learning_rate,
                momentum=sgd_momentum_rate,
                clipnorm=clipnorm,
                clipvalue=clipvalue,
            )
        if optimizer == "adam":
            return modern_optimizers.AdamW(
                weight_decay=0.0,
                learning_rate=learning_rate,
                amsgrad=False,
                clipnorm=clipnorm,
                clipvalue=clipvalue,
            )
        if optimizer == "amsgrad":
            return modern_optimizers.AdamW(
                weight_decay=0.0,
                learning_rate=learning_rate,
                amsgrad=True,
                clipnorm=clipnorm,
                clipvalue=clipvalue,
            )
        if optimizer == "adamw":
            return modern_optimizers.AdamW(
                weight_decay=adamw_weight_decay,
                learning_rate=learning_rate,
                clipnorm=clipnorm,
                clipvalue=clipvalue,
            )
        if optimizer == "muon":
            return modern_optimizers.Muon(
                lr=learning_rate,
                weight_decay=adamw_weight_decay,
                adamw_lr=learning_rate,
                adamw_weight_decay=adamw_weight_decay,
                clipnorm=clipnorm,
                clipvalue=clipvalue,
            )
        if optimizer == "lion":
            return modern_optimizers.Lion(
                learning_rate=learning_rate,
                weight_decay=adamw_weight_decay,
                clipnorm=clipnorm,
                clipvalue=clipvalue,
            )
        raise ValueError(f"Unsupported optimizer {optimizer}")
